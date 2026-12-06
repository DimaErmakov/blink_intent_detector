"""
exam.py
-------
Guided calibration games. No keys, no clicking: each game shows something at a
known screen position, and we ASSUME the player is looking at it (after a short
settle delay). Every (features -> position) pair becomes training data.

Each game contributes a different kind of information:

  1. Star Catch   Stars appear one by one on a grid that reaches the screen
                  edges, twinkle, then burst. -> precise FIXATIONS everywhere.
  2. Pong         Watch the ball in an automatic Pong rally. -> SMOOTH PURSUIT:
                  hundreds of samples along continuous paths. Camera->eye lag
                  is estimated automatically; frames right after bounces are
                  skipped (the eye needs a moment to catch up).
  3. Whack-a-Mole Moles pop up along the very edges and corners (3% margin).
                  -> fixations where the eyes rotate furthest and the model would
                  otherwise extrapolate; makes reading near the screen edges more accurate.
                  (Replaced Fireworks: a leave-one-game-out test on real data showed
                  Fireworks made predictions on the other games' data worse.)
  4. Bubble Pop   Bubbles appear where the model is weakest / has least data
                  (active learning) and pop when the tracker sees you looking at
                  them (or after a moment anyway). -> fills the model's gaps.

The player keeps the head still; only the eyes move. A positioning step first
brings the eyes close enough to the camera and locks a baseline pose; frames
where the head drifts from it are not used. The Exam controller shows an intro
card before each game (SPACE to start), commits each game's samples to the
GazeMapper and refits.
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from dataclasses import dataclass
from typing import Callable, Optional

import cv2
import numpy as np

from gaze_mapper import GazeMapper, ScreenGeometry

FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE, GRAY, DARK = (235, 235, 235), (110, 110, 110), (28, 28, 28)
GREEN, RED, YELLOW, CYAN = (80, 220, 80), (60, 60, 255), (0, 220, 255), (255, 210, 80)
ORANGE, GOLD = (40, 160, 255), (60, 200, 255)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def put_text(img, s, org, color=WHITE, scale=0.7, thick=1, center=False):
    if center:
        (tw, th), _ = cv2.getTextSize(s, FONT, scale, thick)
        org = (int(org[0] - tw / 2), int(org[1] + th / 2))
    cv2.putText(img, s, org, FONT, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, s, org, FONT, scale, color, thick, cv2.LINE_AA)


def ease_out(u: float) -> float:
    u = min(max(u, 0.0), 1.0)
    return 1 - (1 - u) ** 3


def chunk_medians(frames: list, size: int = 5) -> list:
    """Median of consecutive frame chunks: fewer, much less noisy samples."""
    out = []
    for i in range(0, len(frames), size):
        c = frames[i:i + size]
        if len(c) >= max(2, size // 2):
            out.append(np.median(np.vstack(c), axis=0))
    return out


def ipt(p) -> tuple[int, int]:
    return int(round(p[0])), int(round(p[1]))


def draw_star(img, c, r_out, rot, color, r_in_frac=0.45):
    pts = []
    for k in range(10):
        r = r_out if k % 2 == 0 else r_out * r_in_frac
        a = rot + k * math.pi / 5 - math.pi / 2
        pts.append((c[0] + r * math.cos(a), c[1] + r * math.sin(a)))
    cv2.fillPoly(img, [np.int32(pts)], color, cv2.LINE_AA)


def draw_glow(img, c, r, color, layers=4):
    """Cheap soft glow: concentric dim circles."""
    for k in range(layers, 0, -1):
        f = 0.12 * (layers - k + 1) / layers
        cv2.circle(img, ipt(c), int(r * (1 + 0.6 * k)), tuple(int(v * f) for v in color), -1,
                   cv2.LINE_AA)


@dataclass
class ExamContext:
    W: int
    H: int
    geom: ScreenGeometry
    mapper: GazeMapper
    lag: float = 0.10          # camera->eye pursuit lag, measured by Pong
    ear_threshold: Optional[float] = None   # per-user blink threshold (set at setup)
    has_book: bool = False     # a book was given: the end screen leads to the reader


@dataclass
class Frame:
    t: float
    fv: np.ndarray
    valid: bool
    pred: Optional[np.ndarray]
    dist: float
    euler: np.ndarray
    rvec: np.ndarray = None
    tvec: np.ndarray = None
    eye_px: float = 0.0        # eye width in camera pixels (distance proxy)
    face_c: tuple = (0.5, 0.5)  # face centre in normalized camera coords (mirrored)
    ear: float = 0.3           # eye aspect ratio (openness)
    face_ok: bool = True


class Stage:
    title = ""
    instructions: list[str] = []

    def __init__(self, ctx: ExamContext):
        self.ctx = ctx
        self.done = False
        self.samples_X: list = []
        self.samples_Y: list = []
        self.samples_G: list = []

    def begin(self, t: float) -> None: ...
    def update(self, fr: Frame) -> None: ...
    def draw(self, img, t: float) -> None: ...

    def finish(self) -> list[str]:
        return []

    def add(self, fv, xy, g):
        self.samples_X.append(fv)
        self.samples_Y.append((float(xy[0]), float(xy[1])))
        self.samples_G.append(g)

    def corner_label(self, img, s):
        put_text(img, s, (24, 36), GRAY, 0.6)


# --------------------------------------------------------------------------- #
# 1. Star Catch: fixations on a grid
# --------------------------------------------------------------------------- #
class StarCatch(Stage):
    title = "Star Catch"
    instructions = [
        "Golden stars will appear one at a time all over the screen,",
        "including the very corners and edges.",
        "Move your EYES to each star and look right at its centre until it bursts.",
        "20 stars, about 35 seconds.",
    ]
    ARRIVE_S = 0.45     # star zooms in
    SETTLE_S = 0.60     # data collected after this ...
    BURST_AT_S = 1.45   # ... until the star bursts
    BURST_LEN_S = 0.30

    def __init__(self, ctx, nx=5, ny=4, margin=0.05):
        super().__init__(ctx)
        xs = np.linspace(margin, 1 - margin, nx) * ctx.W
        ys = np.linspace(margin, 1 - margin, ny) * ctx.H
        self.targets = [(int(x), int(y)) for y in ys for x in xs]
        random.shuffle(self.targets)
        self.size = int(max(18, 0.018 * ctx.W))
        self.caught = 0

    def begin(self, t):
        self.queue = list(self.targets)
        self.retried: set = set()
        self.bursts: list[tuple[tuple, float]] = []
        self._next(t)

    def _next(self, t):
        if not self.queue:
            self.done = True
            return
        self.tgt = self.queue.pop(0)
        self.t0 = t
        self.frames: list = []

    def update(self, fr):
        if self.done:
            return
        el = fr.t - self.t0
        if self.SETTLE_S <= el < self.BURST_AT_S and fr.valid:
            self.frames.append(fr.fv)
        if el >= self.BURST_AT_S:
            if len(self.frames) >= 4:
                g = self.ctx.mapper.new_group()
                for fv in chunk_medians(self.frames, 5):
                    self.add(fv, self.tgt, g)
                self.caught += 1
            elif self.tgt not in self.retried:      # blink / face lost: try again later
                self.retried.add(self.tgt)
                self.queue.append(self.tgt)
            self.bursts.append((self.tgt, fr.t))
            self._next(fr.t + 0.1)

    def finish(self):
        return [f"{self.title}: {self.caught}/{len(self.targets)} targets captured"]

    def draw(self, img, t):
        self.corner_label(img, f"stars {self.caught}/{len(self.targets)}")
        for (c, tb) in self.bursts:
            u = (t - tb) / self.BURST_LEN_S
            if 0 <= u <= 1:
                for k in range(10):
                    a = k * math.pi / 5 + 0.3
                    r = self.size * (0.8 + 2.6 * ease_out(u))
                    p = (c[0] + r * math.cos(a), c[1] + r * math.sin(a))
                    cv2.circle(img, ipt(p), max(1, int(4 * (1 - u))), GOLD, -1, cv2.LINE_AA)
        if self.done:
            return
        el = t - self.t0
        if el < 0:
            return
        c = self.tgt
        grow = ease_out(el / self.ARRIVE_S)
        twinkle = 1 + 0.08 * math.sin(el * 14)
        r = self.size * (0.3 + 0.7 * grow) * twinkle
        draw_glow(img, c, r * 0.8, GOLD)
        draw_star(img, c, r, el * 1.2, GOLD)
        cv2.circle(img, c, 2, (0, 0, 0), -1, cv2.LINE_AA)        # fixation point
        if el < self.ARRIVE_S:                                    # incoming ring
            rr = int(r + 80 * (1 - grow))
            cv2.circle(img, c, rr, (90, 90, 90), 1, cv2.LINE_AA)


# --------------------------------------------------------------------------- #
# 2. Pong: smooth pursuit
# --------------------------------------------------------------------------- #
class Pong(Stage):
    title = "Pong"
    instructions = [
        "Watch a game of Pong: the two paddles play by themselves.",
        "Follow the BALL with your eyes wherever it goes, including every bounce",
        "off the walls and paddles. Try not to look away from it.",
        "About 35 seconds.",
    ]
    SERVE_S = 1.0          # ball waits at centre before the rally starts
    ONSET_SKIP_S = 0.45    # pursuit onset
    BOUNCE_SKIP_S = 0.25   # eye catches up after a direction change
    LAG_GRID = np.arange(0.0, 0.32, 0.02)
    DEFAULT_LAG = 0.10

    def __init__(self, ctx, duration_s=36.0, speed_frac=0.28):
        super().__init__(ctx)
        W, H = ctx.W, ctx.H
        self.mx, self.my = 0.06 * W, 0.05 * H           # paddle faces / walls
        self.ball_r = max(9, int(0.008 * W))
        self.paddle_h = int(0.14 * H)
        self.duration = duration_s
        self.speed = speed_frac * W
        self._simulate()

    def _simulate(self, h=1 / 240):
        """Precompute the ball path so we can query pos(t - lag) afterwards."""
        W, H = self.ctx.W, self.ctx.H
        x0, x1 = self.mx + self.ball_r, W - self.mx - self.ball_r
        y0, y1 = self.my + self.ball_r, H - self.my - self.ball_r
        p = np.array([W / 2, H / 2])
        ang = math.radians(random.choice([-35, 35, 145, 215]))
        v = self.speed * np.array([math.cos(ang), math.sin(ang)])
        T, P, self.bounces, self.hits = [], [], [], []
        n_serve = int(self.SERVE_S / h)
        for i in range(int((self.SERVE_S + self.duration) / h)):
            t = i * h
            if i > n_serve:
                p = p + v * h
                if p[1] < y0 or p[1] > y1:                       # wall bounce
                    v[1] = -v[1]
                    p[1] = np.clip(p[1], y0, y1)
                    self.bounces.append(t)
                if p[0] < x0 or p[0] > x1:                       # paddle hit: new angle
                    left = p[0] < x0
                    a = math.radians(random.uniform(18, 55)) * random.choice([-1, 1])
                    v = self.speed * np.array([math.cos(a) * (1 if left else -1), math.sin(a)])
                    p[0] = np.clip(p[0], x0, x1)
                    self.bounces.append(t)
                    self.hits.append(t)
            T.append(t)
            P.append(p.copy())
        self.T, self.P = np.array(T), np.array(P)

    def begin(self, t):
        self.t_start = t
        self.frames: list = []
        self.paddles = [self.ctx.H / 2, self.ctx.H / 2]
        self.last_draw_t = t

    def pos(self, t_abs) -> np.ndarray:
        tr = t_abs - self.t_start
        return np.array([np.interp(tr, self.T, self.P[:, 0]),
                         np.interp(tr, self.T, self.P[:, 1])])

    def _usable(self, tr) -> bool:
        if tr < self.SERVE_S + self.ONSET_SKIP_S:
            return False
        return not any(b <= tr <= b + self.BOUNCE_SKIP_S for b in self.bounces)

    def update(self, fr):
        tr = fr.t - self.t_start
        if tr >= self.SERVE_S + self.duration:
            self.done = True
            return
        if fr.valid and self._usable(tr):
            self.frames.append((fr.t, fr.fv))

    def draw(self, img, t):
        W, H = self.ctx.W, self.ctx.H
        tr = t - self.t_start
        rally = sum(1 for h in self.hits if h <= tr)
        self.corner_label(img, f"rally {rally}")
        for y in range(int(self.my), int(H - self.my), 36):              # centre net
            cv2.line(img, (W // 2, y), (W // 2, y + 16), (60, 60, 60), 3)
        cv2.line(img, (0, int(self.my)), (W, int(self.my)), (60, 60, 60), 2)
        cv2.line(img, (0, int(H - self.my)), (W, int(H - self.my)), (60, 60, 60), 2)
        b = self.pos(t)
        dt = min(max(t - self.last_draw_t, 0.0), 0.1)
        self.last_draw_t = t
        for i, x in enumerate((self.mx - 14, W - self.mx)):              # AI paddles
            # each paddle tracks the ball (faster when the ball comes toward it)
            coming = (b[0] < W / 2) if i == 0 else (b[0] > W / 2)
            k = 1 - math.exp(-dt * (9 if coming else 2))
            self.paddles[i] += k * (b[1] - self.paddles[i])
            yc = int(np.clip(self.paddles[i], self.my + self.paddle_h / 2,
                             H - self.my - self.paddle_h / 2))
            cv2.rectangle(img, (int(x), yc - self.paddle_h // 2),
                          (int(x) + 14, yc + self.paddle_h // 2), (200, 200, 200), -1)
        draw_glow(img, b, self.ball_r, WHITE, 3)
        cv2.circle(img, ipt(b), self.ball_r, WHITE, -1, cv2.LINE_AA)
        cv2.circle(img, ipt(b), 2, (0, 0, 0), -1, cv2.LINE_AA)

    def finish(self):
        mapper = self.ctx.mapper
        lag, note = self.DEFAULT_LAG, "default"
        if len(self.frames) > 20 and mapper.is_ready:
            T = np.array([f[0] for f in self.frames])
            P = mapper.predict_batch([f[1] for f in self.frames])
            errs = [np.median(np.linalg.norm(P - np.array([self.pos(tt - L) for tt in T]), axis=1))
                    for L in self.LAG_GRID]
            lag = float(self.LAG_GRID[int(np.argmin(errs))])
            note = "measured"
            self.ctx.lag = lag
        g, g_t0 = None, -1e9
        for i in range(0, len(self.frames) - 2, 3):           # 3-frame (~0.1 s) chunks
            chunk = self.frames[i:i + 3]
            if chunk[-1][0] - chunk[0][0] > 0.25:
                continue
            tm = float(np.mean([c[0] for c in chunk]))
            if tm - g_t0 > 0.5:
                g, g_t0 = mapper.new_group(), tm
            self.add(np.median(np.vstack([c[1] for c in chunk]), axis=0), self.pos(tm - lag), g)
        return [f"Pong: {len(self.hits)} paddle hits watched, eye lag {lag * 1000:.0f} ms ({note})"]


# --------------------------------------------------------------------------- #
# 3. Whack-a-Mole: fixations along the outer edges and corners
# --------------------------------------------------------------------------- #
class EdgeMoles(StarCatch):
    """Fixation targets hugging the screen border (3% margin, tighter than the
    Star Catch grid), including all four corners. Eyes are at their most extreme
    rotation here, where the iris->screen mapping is most curved and where the
    model otherwise has to extrapolate. Good edge coverage also helps the reader
    detect gaze in the bottom scroll zone reliably."""
    title = "Whack-a-Mole"
    instructions = [
        "Moles will pop out of holes all along the very EDGES and CORNERS of the screen.",
        "Move your EYES to each mole and look right at its pink nose",
        "until it gets bonked and ducks back into its hole.",
        "22 moles, about 40 seconds. The edges matter for scrolling while reading!",
    ]
    ARRIVE_S = 0.40
    SETTLE_S = 0.65      # big saccades to the edges take a little longer to land
    BURST_AT_S = 1.60
    BURST_LEN_S = 0.35

    def __init__(self, ctx, margin=0.03):
        super().__init__(ctx)
        W, H = ctx.W, ctx.H
        xs = np.linspace(margin, 1 - margin, 7)
        ys = np.linspace(margin, 1 - margin, 6)[1:-1]          # corners come from xs
        pts = [(x, margin) for x in xs] + [(x, 1 - margin) for x in xs]
        pts += [(margin, y) for y in ys] + [(1 - margin, y) for y in ys]
        self.targets = [(int(x * W), int(y * H)) for x, y in pts]
        random.shuffle(self.targets)
        self.size = int(max(16, 0.014 * W))

    def draw(self, img, t):
        # counter in the middle of the screen: no mole ever appears there
        put_text(img, f"moles {self.caught}/{len(self.targets)}",
                 (self.ctx.W // 2, self.ctx.H // 2), GRAY, 0.6, center=True)
        s = self.size
        for (c, tb) in self.bursts:                           # bonk: spinning stars, mole ducks
            u = (t - tb) / self.BURST_LEN_S
            if 0 <= u <= 1:
                self._hole(img, c)
                # stars circle on the side facing the screen centre (always visible)
                oy = s * 1.4 if c[1] < self.ctx.H / 2 else -s * 1.4
                for k in range(3):
                    a = u * 6 + k * 2 * math.pi / 3
                    p = (c[0] + s * 1.2 * math.cos(a), c[1] + oy + s * 0.35 * math.sin(a))
                    draw_star(img, ipt(p), s * 0.35, a, GOLD)
        if self.done:
            return
        el = t - self.t0
        if el < 0:
            return
        c = self.tgt
        up = ease_out(el / self.ARRIVE_S)
        hole = (c[0], c[1] + int(s * 0.9))
        self._hole(img, c)
        # mole rises out of the hole; nose (fixation point) ends exactly on the target
        cy = int(c[1] + s * 1.2 * (1 - up))
        body = (90, 110, 150)
        cv2.ellipse(img, (c[0], cy + int(s * 0.4)), (int(s * 0.95), int(s * 1.05)), 0, 180, 360,
                    body, -1, cv2.LINE_AA)
        cv2.circle(img, (c[0], cy), int(s * 0.85), body, -1, cv2.LINE_AA)
        for dx in (-0.35, 0.35):                                          # eyes
            cv2.circle(img, (int(c[0] + dx * s), int(cy - s * 0.3)), max(2, s // 7), (20, 20, 20),
                       -1, cv2.LINE_AA)
        cv2.circle(img, (c[0], cy), max(4, int(s * 0.28)), (180, 140, 255), -1, cv2.LINE_AA)  # nose
        cv2.circle(img, (c[0], cy), 2, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.ellipse(img, hole, (int(s * 1.3), int(s * 0.45)), 0, 0, 180, (8, 8, 8), -1,
                    cv2.LINE_AA)                                          # front lip of hole
        cv2.ellipse(img, hole, (int(s * 1.3), int(s * 0.45)), 0, 0, 180, (60, 90, 120), 2,
                    cv2.LINE_AA)

    def _hole(self, img, c):
        s = self.size
        hole = (c[0], c[1] + int(s * 0.9))
        cv2.ellipse(img, hole, (int(s * 1.3), int(s * 0.45)), 0, 0, 360, (8, 8, 8), -1, cv2.LINE_AA)
        cv2.ellipse(img, hole, (int(s * 1.3), int(s * 0.45)), 0, 0, 360, (60, 90, 120), 2,
                    cv2.LINE_AA)


# --------------------------------------------------------------------------- #
# 4. Bubble Pop: adaptive targets, popped by gaze
# --------------------------------------------------------------------------- #
class BubblePop(Stage):
    title = "Bubble Pop"
    instructions = [
        "Bubbles will appear in the spots where the tracker needs more practice.",
        "Look at each bubble: it POPS as soon as the tracker sees you looking at it",
        "(if it takes a moment, just keep looking, it will pop).",
        "14 bubbles, about 25 seconds.",
    ]
    SETTLE_S = 0.55
    MIN_COLLECT_S = 0.45
    MAX_COLLECT_S = 1.4
    DWELL_S = 0.30
    POP_LEN_S = 0.35

    def __init__(self, ctx, n=14):
        super().__init__(ctx)
        self.n = n
        self.size = int(max(20, 0.02 * ctx.W))
        self.pop_radius = max(110.0, 0.07 * ctx.W)
        self.by_gaze = 0

    def begin(self, t):
        self.queue = self.ctx.mapper.suggest_targets(self.n)
        self.total = len(self.queue)
        self.pops: list = []
        self.popped = 0
        self._next(t)

    def _next(self, t):
        if not self.queue:
            self.done = True
            return
        self.tgt = self.queue.pop(0)
        self.t0 = t
        self.frames: list = []
        self.preds: list = []
        self.near_since: Optional[float] = None

    def update(self, fr):
        if self.done:
            return
        el = fr.t - self.t0
        if el < self.SETTLE_S:
            return
        if fr.valid:
            self.frames.append(fr.fv)
            if fr.pred is not None:
                self.preds.append(fr.pred)
        collected = el - self.SETTLE_S
        gaze_pop = False
        if self.preds:
            m = np.median(np.vstack(self.preds[-6:]), axis=0)
            if np.linalg.norm(m - self.tgt) < self.pop_radius:
                self.near_since = self.near_since or fr.t
                gaze_pop = fr.t - self.near_since >= self.DWELL_S
            else:
                self.near_since = None
        if (gaze_pop and collected >= self.MIN_COLLECT_S) or collected >= self.MAX_COLLECT_S:
            if len(self.frames) >= 4:
                g = self.ctx.mapper.new_group()
                for fv in chunk_medians(self.frames, 5):
                    self.add(fv, self.tgt, g)
            self.by_gaze += int(gaze_pop)
            self.popped += 1
            self.pops.append((self.tgt, fr.t))
            self._next(fr.t + 0.12)

    def draw(self, img, t):
        self.corner_label(img, f"bubbles {self.popped}/{self.total}")
        for (c, tp) in self.pops:
            u = (t - tp) / self.POP_LEN_S
            if 0 <= u <= 1:
                cv2.circle(img, c, int(self.size * (1 + 1.5 * ease_out(u))),
                           tuple(int(v * (1 - u)) for v in CYAN), 2, cv2.LINE_AA)
                for k in range(8):
                    a = k * math.pi / 4
                    rr = self.size * (1.2 + 1.8 * ease_out(u))
                    cv2.circle(img, ipt((c[0] + rr * math.cos(a), c[1] + rr * math.sin(a))),
                               max(1, int(3 * (1 - u))), CYAN, -1, cv2.LINE_AA)
        if self.done:
            return
        el = t - self.t0
        if el < 0:
            return
        c = self.tgt
        r = self.size * ease_out(el / 0.35) * (1 + 0.05 * math.sin(el * 6))
        if r < 1:
            return
        cv2.circle(img, c, int(r), (120, 90, 40), -1, cv2.LINE_AA)
        cv2.circle(img, c, int(r), CYAN, 2, cv2.LINE_AA)
        cv2.ellipse(img, (int(c[0] - r * 0.35), int(c[1] - r * 0.35)),
                    (int(r * 0.28), int(r * 0.16)), -40, 0, 360, (240, 240, 240), -1, cv2.LINE_AA)
        cv2.circle(img, c, 2, (0, 0, 0), -1, cv2.LINE_AA)

    def finish(self):
        return [f"Bubble Pop: {self.by_gaze}/{self.total} popped by gaze"]


STAGES: dict[str, Callable] = {"stars": StarCatch, "pong": Pong, "moles": EdgeMoles,
                               "bubbles": BubblePop}
DEFAULT_SEQUENCE = ["stars", "pong", "moles", "bubbles"]

STILL_REMINDER = "Stay roughly where you are and follow with your EYES (small head movements are OK)."


# --------------------------------------------------------------------------- #
# Controller
# --------------------------------------------------------------------------- #
class Exam:
    """setup (positioning) -> [card (SPACE) -> game] x N -> done menu.

    Setup: guides the user close enough that the eyes are large in the camera
    image (more iris pixels = less noise), then locks a baseline head pose.
    During games, frames where the head has moved away from that baseline are
    NOT used for training, and the user is told how to get back.
    """

    # Eye width (corner to corner) in camera pixels: bigger = more iris detail.
    EYE_PX_MIN = 36        # ~ normal laptop distance (arm's length) is fine
    EYE_PX_MAX = 110
    # Allowed drift from the baseline before data collection pauses
    MAX_ROT_DEG = 12.0     # head pose is a model input: natural small moves are fine
    MAX_SHIFT_MM = 70.0
    MAX_DEPTH_MM = 110.0
    RELOCK_AFTER_S = 2.5   # moved this long -> accept the new position as baseline

    def __init__(self, ctx: ExamContext, names: list[str] = None,
                 on_finish: Optional[Callable[[], None]] = None, results_dir: str = "results"):
        self.ctx = ctx
        self.names = list(names or DEFAULT_SEQUENCE)
        self.idx = 0
        self.state = "setup"
        self.stage: Optional[Stage] = None
        self.report: list[str] = []
        self.finished = False
        self.choice: Optional[str] = None       # "track" or "read" after the done menu
        self.on_finish = on_finish
        self.results_dir = results_dir
        self.preview = None                     # mirrored camera image for setup
        self.recent: list[Frame] = []
        self.base_r = self.base_t = None
        self.still = True
        self.move_hint = ""
        self.pos_ok = False
        self.pos_msg = ""
        self.moved_since: Optional[float] = None
        self.relock_note_until = 0.0
        self.diag = {"total": 0, "no_face": 0, "blink": 0, "moved": 0}

    # ---------------------------------------------------------------- per frame
    def update(self, fr: Frame, face_ok: bool):
        self.recent = (self.recent + [fr])[-15:]
        if self.state == "setup":
            self._check_position(fr, face_ok)
            return
        self._check_still(fr, face_ok)
        if self.state == "run":
            d = self.diag
            d["total"] += 1
            if not face_ok:
                d["no_face"] += 1
            elif not fr.valid:
                d["blink"] += 1
            elif not self.still:
                d["moved"] += 1
            if not self.still:
                fr = Frame(fr.t, fr.fv, False, fr.pred, fr.dist, fr.euler, fr.rvec, fr.tvec,
                           fr.eye_px, fr.face_c, fr.ear, fr.face_ok)
            self.stage.update(fr)
            if self.stage.done:
                self._end_stage(commit=True)

    def _check_position(self, fr, face_ok):
        if not face_ok:
            self.pos_ok, self.pos_msg = False, "Can't see your face - look at the screen"
            return
        fx, fy = fr.face_c
        if not (0.25 < fx < 0.75 and 0.2 < fy < 0.8):
            self.pos_ok, self.pos_msg = False, "Centre your face in the camera view"
        elif fr.eye_px < self.EYE_PX_MIN:
            self.pos_ok, self.pos_msg = False, "Move a little CLOSER to the screen"
        elif fr.eye_px > self.EYE_PX_MAX:
            self.pos_ok, self.pos_msg = False, "A little too close - move back slightly"
        else:
            self.pos_ok, self.pos_msg = True, "Perfect - stay right here"

    def _check_still(self, fr, face_ok):
        if self.base_r is None or not face_ok:
            self.still, self.move_hint = True, ""
            return
        # median of the last few frames: PnP jitter alone never trips the check
        ok = [f for f in self.recent[-5:] if f.face_ok and np.any(f.tvec)]
        if not ok:
            return
        rv = np.median(np.vstack([f.rvec for f in ok]), axis=0)
        tv = np.median(np.vstack([f.tvec for f in ok]), axis=0)
        R0, _ = cv2.Rodrigues(self.base_r.reshape(3, 1))
        R1, _ = cv2.Rodrigues(rv.reshape(3, 1))
        rel, _ = cv2.Rodrigues(R0.T @ R1)                 # true relative rotation
        d_rot = float(np.degrees(np.linalg.norm(rel)))
        d = tv - self.base_t
        hints = []
        if d[0] > self.MAX_SHIFT_MM:
            hints.append("move a little to your RIGHT")
        elif d[0] < -self.MAX_SHIFT_MM:
            hints.append("move a little to your LEFT")
        if d[1] > self.MAX_SHIFT_MM:
            hints.append("sit up a little")
        elif d[1] < -self.MAX_SHIFT_MM:
            hints.append("lower your head a little")
        if d[2] > self.MAX_DEPTH_MM:
            hints.append("lean in a little")
        elif d[2] < -self.MAX_DEPTH_MM:
            hints.append("lean back a little")
        if d_rot > self.MAX_ROT_DEG and not hints:
            hints.append("face the screen straight on")
        self.still = not hints
        self.move_hint = ", ".join(hints)
        if self.still:
            self.moved_since = None
        else:
            self.moved_since = self.moved_since or fr.t
            if fr.t - self.moved_since >= self.RELOCK_AFTER_S:
                # They've settled somewhere new: accept it rather than lose the game's data
                self._lock_baseline()
                self.still, self.move_hint, self.moved_since = True, "", None
                self.relock_note_until = fr.t + 1.5

    def _lock_baseline(self, set_ear: bool = False):
        ok = [f for f in self.recent if f.face_ok and np.any(f.tvec)]
        if ok:
            self.base_r = np.median(np.vstack([f.rvec for f in ok]), axis=0)
            self.base_t = np.median(np.vstack([f.tvec for f in ok]), axis=0)
        if set_ear:
            ears = [f.ear for f in ok if f.ear > 0.05]
            if ears:
                # Blink cutoff relative to YOUR open-eye EAR. Looking down from
                # close up narrows the eyes a lot; a fixed 0.20 then reads as a
                # "blink" and silently discards the frame.
                self.ctx.ear_threshold = float(np.clip(0.55 * np.median(ears), 0.10, 0.20))
                print(f"[calib] open-eye EAR {np.median(ears):.3f} -> blink threshold "
                      f"{self.ctx.ear_threshold:.3f}")

    # ---------------------------------------------------------------- flow
    def on_key(self, key: int, t: float) -> None:
        ch = key & 0xFF
        if ch == 27:                                  # ESC: skip
            if self.state == "run":
                self._end_stage(commit=False)
            elif self.state == "card":
                self.stage = STAGES[self.names[self.idx]](self.ctx)
                self._end_stage(commit=False)
            elif self.state == "setup":
                self._lock_baseline(set_ear=True)
                self.state = "card"
            return
        if self.state == "setup" and ch == 32 and self.pos_ok:
            self._lock_baseline(set_ear=True)
            self.state = "card"
        elif self.state == "card" and ch == 32:
            self._lock_baseline()                     # re-lock: small shifts between games are fine
            self.diag = {"total": 0, "no_face": 0, "blink": 0, "moved": 0}
            self.stage = STAGES[self.names[self.idx]](self.ctx)
            self.stage.begin(t + 0.4)
            self.state = "run"
        elif self.state == "done":
            if ch == ord("r"):
                self.choice = "read"
            elif ch == 32:
                self.choice = "track"
            if self.choice:
                self.finished = True

    def _end_stage(self, commit: bool):
        st = self.stage
        if commit:
            lines = st.finish()
            d = self.diag
            if d["total"]:
                used = d["total"] - d["no_face"] - d["blink"] - d["moved"]
                lines.append(f"  frames: {d['total']} total, {100 * used / d['total']:.0f}% usable "
                             f"(no face {d['no_face']}, blink/eyes closed {d['blink']}, "
                             f"moved {d['moved']})")
            if st.samples_X:
                n = self.ctx.mapper.add_samples(st.samples_X, st.samples_Y, st.samples_G)
                lines.append(f"  +{n} samples -> {self.ctx.mapper.status_text()}")
        else:
            lines = [f"{st.title}: skipped"]
        self.report += lines
        print("[calib] " + "\n[calib] ".join(lines))
        self.idx += 1
        self.stage = None
        if self.idx >= len(self.names):
            self.state = "done"
            self._write_results()
            if self.on_finish:
                self.on_finish()
        else:
            self.state = "card"

    def _write_results(self):
        """Log calibration quality for the report (no extra test needed)."""
        try:
            os.makedirs(self.results_dir, exist_ok=True)
            path = os.path.join(self.results_dir,
                                f"calibration_{time.strftime('%Y%m%d_%H%M%S')}.json")
            m = self.ctx.mapper
            cv = m.cross_val_error_px()
            out = {"stages": self.report, "model": m.model_kind, "alpha": m.last_alpha,
                   "n_samples": m.n_samples, "n_groups": m.n_groups, "cv_error_px": cv}
            if cv:
                ppd = self.ctx.geom.px_per_deg
                out["cv_error_deg_approx"] = {k: cv[k] / ppd for k in ("mean", "median", "rmse")}
            with open(path, "w") as fh:
                json.dump(out, fh, indent=2)
            print(f"[calib] quality log: {path}")
        except Exception as exc:
            print(f"[warn] could not write calibration log: {exc}")

    # ---------------------------------------------------------------- drawing
    def draw(self, img, t, face_ok: bool):
        W, H = self.ctx.W, self.ctx.H
        cx, cy = W // 2, H // 2
        if self.state == "setup":
            self._draw_setup(img, face_ok)
            return
        if self.state == "run" and self.stage is not None:
            self.stage.draw(img, t)
            if not face_ok:
                put_text(img, "face not visible", (cx, 60), RED, 0.75, center=True)
            elif not self.still:
                put_text(img, f"Please hold still: {self.move_hint}", (cx, 60), RED, 0.75,
                         center=True)
            elif t < self.relock_note_until:
                put_text(img, "OK - new position accepted, keep still", (cx, 60), YELLOW, 0.7,
                         center=True)
            return
        if self.state == "card":
            cls = STAGES[self.names[self.idx]]
            put_text(img, f"Game {self.idx + 1} of {len(self.names)}", (cx, cy - 190), GRAY,
                     0.65, center=True)
            put_text(img, cls.title, (cx, cy - 135), YELLOW, 1.5, 2, center=True)
            for k, s in enumerate(cls.instructions):
                put_text(img, s, (cx, cy - 60 + 38 * k), WHITE, 0.75, center=True)
            y = cy - 60 + 38 * len(cls.instructions) + 30
            put_text(img, STILL_REMINDER, (cx, y), CYAN, 0.7, center=True)
            put_text(img, "Press SPACE to start", (cx, y + 70), GREEN, 0.95, 2, center=True)
            if not self.still and face_ok:
                put_text(img, f"(you've moved: {self.move_hint})", (cx, y + 115), RED, 0.65,
                         center=True)
            return
        if self.state == "done":
            m = self.ctx.mapper
            put_text(img, "Calibration complete!", (cx, cy - 120), GREEN, 1.5, 2, center=True)
            cv = m.cross_val_error_px()
            if cv:
                put_text(img, f"estimated accuracy ~{cv['mean'] / self.ctx.geom.px_per_deg:.1f} deg "
                              f"({cv['mean']:.0f} px)", (cx, cy - 60), GRAY, 0.7, center=True)
            if self.ctx.has_book:
                put_text(img, "Press SPACE to start reading your book", (cx, cy + 20), GREEN,
                         1.0, 2, center=True)
                put_text(img, "look at the bottom of the screen to scroll - blink on purpose "
                              "to turn the page", (cx, cy + 75), GRAY, 0.65, center=True)
            else:
                put_text(img, "SPACE   start eye tracking (red dot)", (cx, cy + 10), WHITE, 0.9,
                         center=True)
                put_text(img, "R   read a book with gaze auto-scroll", (cx, cy + 60), YELLOW,
                         0.9, center=True)
                put_text(img, "(you can also press R any time later)", (cx, cy + 105), GRAY,
                         0.6, center=True)

    def _draw_setup(self, img, face_ok):
        W, H = self.ctx.W, self.ctx.H
        cx = W // 2
        put_text(img, "Get into position", (cx, 70), YELLOW, 1.4, 2, center=True)
        lines = ["Sit comfortably facing the screen, about an arm's length away, face well lit.",
                 "If the bar below is not GREEN, move a little closer until it is.",
                 "During the games, stay roughly in this position and follow things",
                 "mainly with your EYES. Small natural head movements are fine."]
        for k, s in enumerate(lines):
            put_text(img, s, (cx, 125 + 34 * k), WHITE, 0.7, center=True)
        top = 125 + 34 * len(lines) + 20
        if self.preview is not None:
            pw = min(560, W // 3)
            ph = int(self.preview.shape[0] * pw / self.preview.shape[1])
            ph = min(ph, H - top - 190)
            pw = int(self.preview.shape[1] * ph / self.preview.shape[0])
            x0 = cx - pw // 2
            img[top:top + ph, x0:x0 + pw] = cv2.resize(self.preview, (pw, ph))
            cv2.rectangle(img, (x0 - 1, top - 1), (x0 + pw, top + ph),
                          GREEN if self.pos_ok else GRAY, 2)
            top += ph + 30
        # distance meter (eye size)
        eye_px = self.recent[-1].eye_px if self.recent else 0.0
        bw = 500
        x0 = cx - bw // 2
        lo, hi = 15.0, 130.0
        cv2.rectangle(img, (x0, top), (x0 + bw, top + 18), (60, 60, 60), -1)
        g0 = int(x0 + bw * (self.EYE_PX_MIN - lo) / (hi - lo))
        g1 = int(x0 + bw * (self.EYE_PX_MAX - lo) / (hi - lo))
        cv2.rectangle(img, (g0, top), (g1, top + 18), (40, 90, 40), -1)
        if face_ok:
            px = int(x0 + bw * np.clip((eye_px - lo) / (hi - lo), 0, 1))
            cv2.rectangle(img, (px - 4, top - 6), (px + 4, top + 24),
                          GREEN if self.pos_ok else RED, -1)
        put_text(img, "far", (x0 - 50, top + 14), GRAY, 0.55)
        put_text(img, "close", (x0 + bw + 12, top + 14), GRAY, 0.55)
        put_text(img, self.pos_msg, (cx, top + 55), GREEN if self.pos_ok else RED, 0.8,
                 center=True)
        if self.pos_ok:
            put_text(img, "Press SPACE when you're comfortable", (cx, top + 100), GREEN, 0.9, 2,
                     center=True)
