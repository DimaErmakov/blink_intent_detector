"""
gaze_mapper.py
--------------
Maps the 12-D feature vector from face_tracker.FaceFeatures.feature_vector()

    [ L_iris_x, L_iris_y, L_lid,  R_iris_x, R_iris_y, R_lid,  rvec(3),  tvec(3) ]

to screen pixels (x, y). Eye-focused design with optional head interaction:

    eye features (iris_x, iris_y, lid; L/R averaged) -> StandardScaler -> polynomial (1..3)
    head pose    (rvec, tvec)                        -> FIXED physical scaling -> linear
                                                     -> Ridge

* All the model's flexibility goes to the eyes: the iris->screen mapping is
  curved (rotation of a sphere, then perspective onto a flat screen), so
  degree-2/3 terms in the eye features matter.
* "full2" (chosen by CV when it helps) adds eye x head cross terms, so natural
  head movement at a normal sitting distance is compensated.
* Otherwise head pose is a small linear correction for residual drift. It is scaled
  by fixed physical units (0.1 rad, 30 mm) instead of StandardScaler: with a
  still head its variance is mostly PnP noise, and standardizing would blow that
  noise up into "important" features.

Model selection (every refit)
  * Candidates: linear Ridge, and degree-2 Ridge once there are enough samples.
  * Ridge alpha and linear-vs-quadratic are chosen by GROUPED K-fold CV.
    Samples carry a group id (one exam target, one pursuit chunk, one click).
    Frames from the same target are nearly duplicates, so ordinary LOO would
    leak and pick an overfit model; grouping keeps every fold honest.
  * CV is done in closed form with one SVD per fold, so the whole alpha grid
    costs about as much as a single fit.
  * Robust pass: samples with residual > 4x the median residual (where the user
    glanced away, mis-tracked frames) are excluded and the model is refit.
    For a Rayleigh-distributed 2-D error, 4x median is about 4.7 sigma.

Also: adaptive target suggestion (for the "Bullseye" stage), screen geometry /
angular error, and evaluation logging.
"""

from __future__ import annotations

import csv
import json
import os
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, PolynomialFeatures, StandardScaler

RAW_DIM = 12          # face_tracker feature vector length
EYE_BLOCK = 3         # per-eye features: iris_x, iris_y, lid
MIN_LINEAR = 4        # samples before any prediction
MIN_POLY = 30         # samples before the quadratic model may compete
MIN_POLY3 = 150       # samples before the cubic (eye-only) model may compete
MIN_ROBUST = 40       # samples before outlier trimming kicks in
ALPHAS = np.logspace(-3, 4, 15)
# Kernel residual stage (supervised, non-parametric, lightweight)
MIN_KERNEL = 60       # inlier samples before the RBF residual model may compete
GAMMAS = [0.03, 0.1, 0.3, 1.0]
K_ALPHAS = [0.03, 0.1, 0.3, 1.0, 3.0]
KERNEL_GAIN = 0.97    # must cut grouped-CV RMSE by >= 3% to be used


def _rbf(A, B, gamma):
    d = (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2.0 * A @ B.T
    return np.exp(-gamma * np.maximum(d, 0.0))


class HybridModel:
    """Polynomial ridge (global shape; extrapolates sensibly to the screen edges)
    + RBF kernel ridge fitted to its residuals (local corrections the polynomial
    can't express). Far from the training data the kernel term decays to 0, so
    the model falls back to the polynomial instead of to the mean."""

    def __init__(self, base, embed, Z, coef, gamma):
        self.base, self.embed, self.Z, self.coef, self.gamma = base, embed, Z, coef, gamma

    def predict(self, X):
        return self.base.predict(X) + _rbf(self.embed.transform(X), self.Z, self.gamma) @ self.coef


def combine_eyes(X: np.ndarray) -> np.ndarray:
    """12-D raw -> 9-D model input: average the L/R eye blocks.

    Both eyes rotate together, so their features are nearly collinear; averaging
    halves landmark noise and shrinks the degree-2 expansion (90 -> 54 terms)."""
    X = np.atleast_2d(X)
    eyes = 0.5 * (X[:, 0:EYE_BLOCK] + X[:, EYE_BLOCK:2 * EYE_BLOCK])
    return np.hstack([eyes, X[:, 2 * EYE_BLOCK:]])


EYE_COLS = [0, 1, 2]                 # after combine_eyes: iris_x, iris_y, lid
HEAD_COLS = [3, 4, 5, 6, 7, 8]       # rvec(3), tvec(3)
HEAD_SCALE = np.array([0.1, 0.1, 0.1, 30.0, 30.0, 30.0])
DEGREES = {"linear": 1, "poly2": 2, "poly3": 3, "full2": 2}


def _scale_head(X):
    return np.asarray(X, dtype=np.float64) / HEAD_SCALE


# Typical head position (mm) subtracted before cross terms so products are
# "deviation from a normal pose" x "eye position", not "550 mm" x "eye position".
HEAD_CENTER = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 600.0])


def _center_scale_head(X):
    return (np.asarray(X, dtype=np.float64) - HEAD_CENTER) / HEAD_SCALE


def _design(kind: str):
    """Unfitted feature pipeline (without the regressor) for a model kind:
    polynomial in the eye features, linear in (fixed-scaled) head pose."""
    deg = DEGREES[kind]
    if kind == "full2":
        # Full quadratic over eyes AND head (eye x head cross terms): lets the
        # same eye position map to different screen points as the head moves.
        # Head still uses fixed physical scaling so PnP jitter isn't amplified.
        base = ColumnTransformer([("eye", StandardScaler(), EYE_COLS),
                                  ("head", FunctionTransformer(_center_scale_head), HEAD_COLS)])
        return make_pipeline(base, PolynomialFeatures(2, include_bias=False))
    eye = (make_pipeline(StandardScaler(), PolynomialFeatures(deg, include_bias=False))
           if deg > 1 else StandardScaler())
    return make_pipeline(ColumnTransformer([
        ("eye", eye, EYE_COLS),
        ("head", FunctionTransformer(_scale_head), HEAD_COLS),
    ]))


def _grouped_cv_sse(Phi, Y, groups, alphas, k):
    """Sum of squared 2-D errors for each alpha under GroupKFold, plus per-sample
    error norms for every alpha (n_alphas, n). Closed-form ridge via SVD."""
    n = len(Phi)
    sse = np.zeros(len(alphas))
    errs = np.zeros((len(alphas), n))
    for tr, te in GroupKFold(n_splits=k).split(Phi, Y, groups):
        mx, my = Phi[tr].mean(0), Y[tr].mean(0)
        U, s, Vt = np.linalg.svd(Phi[tr] - mx, full_matrices=False)
        UtY = U.T @ (Y[tr] - my)
        Zte = (Phi[te] - mx) @ Vt.T
        for i, a in enumerate(alphas):
            pred = Zte @ ((s / (s ** 2 + a))[:, None] * UtY) + my
            e = np.linalg.norm(pred - Y[te], axis=1)
            errs[i, te] = e
            sse[i] += np.sum(e ** 2)
    return sse, errs


class GazeMapper:
    def __init__(
        self,
        screen_w: int,
        screen_h: int,
        min_linear: int = MIN_LINEAR,
        min_poly: int = MIN_POLY,
        clamp_margin_px: int = 0,
        robust: bool = True,
        allow_poly: bool = True,
    ):
        self.screen_w, self.screen_h = int(screen_w), int(screen_h)
        self.min_linear, self.min_poly = min_linear, min_poly
        self.clamp_margin_px = clamp_margin_px
        self.robust = robust
        self.allow_poly = allow_poly

        self.X: list[np.ndarray] = []     # raw 12-D feature vectors
        self.Y: list[np.ndarray] = []     # screen targets (px)
        self.G: list[int] = []            # group ids
        self._next_group = 0

        self.model: Optional[Pipeline] = None
        self.model_kind = "none"
        self.last_alpha: Optional[float] = None
        self.cv_stats: Optional[dict] = None     # grouped-CV error of chosen model
        self.inlier_mask: Optional[np.ndarray] = None
        self.train_residuals: Optional[np.ndarray] = None

    # ------------------------------------------------------------- data
    @property
    def n_samples(self) -> int:
        return len(self.X)

    @property
    def n_groups(self) -> int:
        return len(set(self.G))

    def new_group(self) -> int:
        self._next_group += 1
        return self._next_group

    def add_sample(self, features, target_xy, group: Optional[int] = None,
                   refit: bool = True) -> None:
        self.add_samples([features], [target_xy],
                         [group if group is not None else self.new_group()], refit)

    def add_samples(self, X, Y, groups, refit: bool = True) -> int:
        added = 0
        for f, y, g in zip(X, Y, groups):
            f = np.asarray(f, dtype=np.float64).ravel()
            if f.shape[0] != RAW_DIM:
                raise ValueError(f"expected {RAW_DIM}-D features, got {f.shape[0]}")
            if not np.all(np.isfinite(f)):
                continue
            self.X.append(f)
            self.Y.append(np.asarray(y, dtype=np.float64).ravel()[:2])
            self.G.append(int(g))
            self._next_group = max(self._next_group, int(g))
            added += 1
        if refit and added:
            self.fit()
        return added

    def undo_last(self) -> None:
        """Remove the most recent group (one click / one exam target)."""
        if not self.G:
            return
        g = self.G[-1]
        keep = [i for i, gi in enumerate(self.G) if gi != g]
        self.X = [self.X[i] for i in keep]
        self.Y = [self.Y[i] for i in keep]
        self.G = [self.G[i] for i in keep]
        self.fit()

    def reset(self) -> None:
        self.X, self.Y, self.G = [], [], []
        self.model, self.model_kind, self.last_alpha = None, "none", None
        self.cv_stats = self.inlier_mask = self.train_residuals = None

    # ------------------------------------------------------------- model
    def _transform(self, X) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        return combine_eyes(X)

    def _select(self, X, Y, G):
        """Pick (kind, alpha) by grouped CV. Returns (kind, alpha, cv_errs)."""
        n, ng = len(X), len(set(G))
        kinds = ["linear"]
        if self.allow_poly and n >= self.min_poly:
            kinds.append("poly2")
        if self.allow_poly and n >= MIN_POLY3 and ng >= 20:
            kinds.append("poly3")
        if self.allow_poly and n >= 2 * self.min_poly:
            kinds.append("full2")
        if ng < 3:
            return "linear", 1.0, None
        k = min(5, ng)
        best = None
        for kind in kinds:
            Phi = _design(kind).fit_transform(X)
            sse, errs = _grouped_cv_sse(Phi, Y, G, ALPHAS, k)
            i = int(np.argmin(sse))
            if best is None or sse[i] < best[0]:
                best = (sse[i], kind, float(ALPHAS[i]), errs[i])
        return best[1], best[2], best[3]

    def _fit_once(self, X, Y, G):
        kind, alpha, cv_errs = self._select(X, Y, G)
        model = Pipeline(_design(kind).steps + [("ridge", Ridge(alpha=alpha))])
        model.fit(X, Y)
        return model, kind, alpha, cv_errs

    def fit(self) -> None:
        n = self.n_samples
        if n < self.min_linear:
            self.model, self.model_kind, self.last_alpha = None, "none", None
            self.cv_stats = self.inlier_mask = self.train_residuals = None
            return
        X = self._transform(np.vstack(self.X))
        Y = np.vstack(self.Y)
        G = np.asarray(self.G)
        mask = np.ones(n, bool)

        model, kind, alpha, cv_errs = self._fit_once(X, Y, G)
        res = np.linalg.norm(model.predict(X) - Y, axis=1)
        if self.robust and n >= MIN_ROBUST:
            thr = max(4.0 * float(np.median(res)), 40.0)
            mask = res <= thr
            if (~mask).any() and mask.sum() >= self.min_linear:
                model, kind, alpha, cv_errs = self._fit_once(X[mask], Y[mask], G[mask])
                res = np.linalg.norm(model.predict(X) - Y, axis=1)

        # Optional non-parametric residual stage, kept only if grouped CV says so
        if mask.sum() >= MIN_KERNEL and len(set(G[mask])) >= 15:
            r = self._kernel_cv(X[mask], Y[mask], G[mask], kind, alpha)
            if r is not None:
                gamma, ka, k_errs, embed = r
                Zm = embed.transform(X[mask])
                R = Y[mask] - model.predict(X[mask])
                coef = np.linalg.solve(_rbf(Zm, Zm, gamma) + ka * np.eye(len(Zm)), R)
                model = HybridModel(model, embed, Zm, coef, gamma)
                kind, cv_errs = f"{kind}+rbf", k_errs
                res = np.linalg.norm(model.predict(X) - Y, axis=1)

        self.model, self.model_kind, self.last_alpha = model, kind, alpha
        self.inlier_mask, self.train_residuals = mask, res
        if cv_errs is not None:
            self.cv_stats = {"mean": float(cv_errs.mean()),
                             "median": float(np.median(cv_errs)),
                             "rmse": float(np.sqrt(np.mean(cv_errs ** 2))),
                             "n": int(mask.sum()), "groups": int(len(set(G[mask]))),
                             "outliers": int((~mask).sum())}
        else:
            self.cv_stats = None

    def _kernel_cv(self, X, Y, G, kind, alpha):
        """Grouped CV of base-only vs base + RBF residual over (gamma, alpha).
        One eigendecomposition per (fold, gamma) covers every alpha.
        Returns (gamma, alpha, per-sample errors, fitted embedding) or None."""
        n = len(X)
        embed = _design("linear").fit(X)          # standardized eyes + scaled head
        Z = embed.transform(X)
        base_err = np.zeros(n)
        k_err = np.zeros((len(GAMMAS), len(K_ALPHAS), n))
        for tr, te in GroupKFold(n_splits=min(5, len(set(G)))).split(X, Y, G):
            b = Pipeline(_design(kind).steps + [("ridge", Ridge(alpha=alpha))]).fit(X[tr], Y[tr])
            R = Y[tr] - b.predict(X[tr])
            Pb = b.predict(X[te])
            base_err[te] = np.linalg.norm(Pb - Y[te], axis=1)
            for gi, g in enumerate(GAMMAS):
                lam, Q = np.linalg.eigh(_rbf(Z[tr], Z[tr], g))
                QtR = Q.T @ R
                Kte = _rbf(Z[te], Z[tr], g)
                for ai, a in enumerate(K_ALPHAS):
                    coef = Q @ (QtR / (lam + a)[:, None])
                    k_err[gi, ai, te] = np.linalg.norm(Pb + Kte @ coef - Y[te], axis=1)
        sse = (k_err ** 2).sum(-1)
        gi, ai = np.unravel_index(int(np.argmin(sse)), sse.shape)
        if sse[gi, ai] < KERNEL_GAIN ** 2 * float((base_err ** 2).sum()):
            return GAMMAS[gi], K_ALPHAS[ai], k_err[gi, ai], embed
        return None

    @property
    def is_ready(self) -> bool:
        return self.model is not None

    def predict(self, features) -> Optional[np.ndarray]:
        """(x, y) in screen pixels, clamped to the screen; None if no model yet."""
        if self.model is None:
            return None
        xy = self.model.predict(self._transform(features))[0]
        m = self.clamp_margin_px
        xy[0] = np.clip(xy[0], -m, self.screen_w - 1 + m)
        xy[1] = np.clip(xy[1], -m, self.screen_h - 1 + m)
        return xy

    def predict_batch(self, X) -> Optional[np.ndarray]:
        """Unclamped predictions for many feature vectors (analysis use)."""
        if self.model is None or len(X) == 0:
            return None
        return self.model.predict(self._transform(np.vstack(X)))

    def cross_val_error_px(self) -> Optional[dict]:
        """Grouped-CV pixel error of the current model (computed during fit)."""
        return self.cv_stats

    def status_text(self) -> str:
        if self.model_kind == "none":
            return f"model=none (need {self.min_linear - self.n_samples} more), n={self.n_samples}"
        cv = f", CV~{self.cv_stats['mean']:.0f}px" if self.cv_stats else ""
        return (f"model={self.model_kind}, n={self.n_samples}/{self.n_groups}grp, "
                f"alpha={self.last_alpha:g}{cv}")

    # ------------------------------------------------------------- active learning
    def suggest_targets(self, n: int, margin: float = 0.05, rng=None) -> list[tuple[int, int]]:
        """Pick n screen points where the model most needs data.

        Score = distance to the nearest existing training target (coverage gaps)
              + 1.5 x locally weighted mean training residual (where it's wrong).
        Greedy, re-scoring after each pick so the picks spread out."""
        rng = rng or np.random.default_rng()
        W, H = self.screen_w, self.screen_h
        gx = np.linspace(margin, 1 - margin, 10) * W
        gy = np.linspace(margin, 1 - margin, 7) * H
        C = np.array([(x, y) for y in gy for x in gx])
        C += rng.uniform(-0.02, 0.02, C.shape) * [W, H]   # jitter: don't repeat exact spots
        if not self.Y:
            idx = rng.choice(len(C), size=min(n, len(C)), replace=False)
            return [tuple(map(int, C[i])) for i in idx]

        P = np.vstack(self.Y)
        d_near = np.min(np.linalg.norm(C[:, None] - P[None], axis=2), axis=1)
        if self.train_residuals is not None:
            sig = 0.12 * W
            w = np.exp(-np.sum((C[:, None] - P[None]) ** 2, axis=2) / (2 * sig ** 2))
            local = (w @ self.train_residuals) / np.maximum(w.sum(1), 1e-9)
        else:
            local = np.zeros(len(C))
        picks = []
        for _ in range(min(n, len(C))):
            i = int(np.argmax(d_near + 1.5 * local))
            picks.append(tuple(map(int, C[i])))
            d_near = np.minimum(d_near, np.linalg.norm(C - C[i], axis=1))
            local[i] = -1e9                         # never pick the same cell twice
        return picks

    # ------------------------------------------------------------- persistence
    def save(self, path: str = "calibration.npz") -> None:
        if not self.X:
            raise ValueError("no calibration samples to save")
        meta = {"screen_w": self.screen_w, "screen_h": self.screen_h, "raw_dim": RAW_DIM,
                "saved_at": time.strftime("%Y-%m-%d %H:%M:%S")}
        np.savez(path, X=np.vstack(self.X), Y=np.vstack(self.Y), G=np.asarray(self.G),
                 meta=json.dumps(meta))

    def load(self, path: str = "calibration.npz", append: bool = False) -> int:
        data = np.load(path, allow_pickle=False)
        X, Y = data["X"], data["Y"].astype(np.float64)
        if X.shape[1] != RAW_DIM:
            raise ValueError(f"file has {X.shape[1]}-D features but the tracker now "
                             f"produces {RAW_DIM}-D (older version) - please recalibrate")
        meta = json.loads(str(data["meta"]))
        if (meta["screen_w"], meta["screen_h"]) != (self.screen_w, self.screen_h):
            Y[:, 0] *= self.screen_w / meta["screen_w"]
            Y[:, 1] *= self.screen_h / meta["screen_h"]
        if not append:
            self.reset()
        base = self._next_group
        G = data["G"] + base if "G" in data else np.arange(1, len(X) + 1) + base
        self.add_samples(list(X), list(Y), list(G), refit=True)
        return len(X)


# --------------------------------------------------------------------------- #
# Error metrics
# --------------------------------------------------------------------------- #
@dataclass
class ScreenGeometry:
    """Physical screen info to convert pixels to visual angle. The viewer's eye
    is assumed to be on the normal through the screen centre at `distance_mm`."""
    width_px: int
    height_px: int
    width_mm: float
    height_mm: float

    @property
    def mm_per_px(self) -> tuple[float, float]:
        return self.width_mm / self.width_px, self.height_mm / self.height_px

    def px_to_mm(self, xy) -> np.ndarray:
        sx, sy = self.mm_per_px
        xy = np.asarray(xy, dtype=np.float64)
        return np.array([(xy[0] - self.width_px / 2) * sx, (xy[1] - self.height_px / 2) * sy])

    def angular_error_deg(self, pred_xy, true_xy, distance_mm: float) -> float:
        p = np.append(self.px_to_mm(pred_xy), distance_mm)
        t = np.append(self.px_to_mm(true_xy), distance_mm)
        c = np.dot(p, t) / (np.linalg.norm(p) * np.linalg.norm(t))
        return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


    @property
    def px_per_deg(self) -> float:
        """Pixels per degree of visual angle at the screen centre (default 55 cm)."""
        return self.px_per_deg_at(550.0)

    def px_per_deg_at(self, distance_mm: float) -> float:
        return distance_mm * np.tan(np.radians(1.0)) / self.mm_per_px[0]


# --------------------------------------------------------------------------- #
# Fixation-aware smoothing of the on-screen gaze point
# --------------------------------------------------------------------------- #
class GazeStabilizer:
    """Turns noisy per-frame predictions into a calm, smoothly moving point.

    Model of viewing behaviour: people FIXATE (hold a spot for hundreds of ms)
    and occasionally SACCADE (jump) to a new spot. So:

      1. Spike rejection   - component-wise median of the last `window_s` of
                             raw predictions.
      2. Fixation lock     - an anchor point is held while the median stays
                             within `fix_radius_px` of it; inside that radius the
                             anchor only drifts very slowly (time constant
                             `drift_tau_s`), so jitter is ignored but small
                             systematic offsets still self-correct.
      3. Saccade detection - if the median stays OUTSIDE the radius for
                             `saccade_hold_s`, the gaze has really moved: the
                             anchor jumps to the new spot and the old samples are
                             flushed so they don't drag it back.
      4. Smooth glide      - the displayed point follows the anchor with a
                             critically damped spring (no overshoot, no jumps;
                             ~90% of the way in about 0.6/spring_hz seconds).

    Blinks / no face: call update(None, t); the point keeps gliding to the
    current anchor and then holds.
    """

    def __init__(self, fix_radius_px: float = 110.0, window_s: float = 0.25,
                 saccade_hold_s: float = 0.12, drift_tau_s: float = 0.7,
                 spring_hz: float = 2.6):
        self.R = fix_radius_px
        self.window_s = window_s
        self.saccade_hold_s = saccade_hold_s
        self.drift_tau_s = drift_tau_s
        self.omega = 2 * np.pi * spring_hz
        self.reset()

    def reset(self) -> None:
        self.buf: list[tuple[float, np.ndarray]] = []
        self.anchor: Optional[np.ndarray] = None
        self.pos: Optional[np.ndarray] = None
        self.vel = np.zeros(2)
        self.out_since: Optional[float] = None
        self.t: Optional[float] = None

    def update(self, raw, t: float) -> Optional[np.ndarray]:
        dt = 0.0 if self.t is None else min(max(t - self.t, 0.0), 0.1)
        self.t = t
        if raw is not None:
            raw = np.asarray(raw, dtype=np.float64)
            self.buf.append((t, raw))
            self.buf = [(ts, p) for ts, p in self.buf if t - ts <= self.window_s]
            med = np.median(np.vstack([p for _, p in self.buf]), axis=0)
            if self.anchor is None:
                self.anchor, self.pos = med.copy(), med.copy()
            elif np.linalg.norm(med - self.anchor) > self.R:
                if self.out_since is None:
                    self.out_since = t
                if t - self.out_since >= self.saccade_hold_s:
                    self.anchor = med.copy()            # new fixation
                    self.buf = [(ts, p) for ts, p in self.buf
                                if np.linalg.norm(p - med) <= self.R]
                    self.out_since = None
            else:
                self.out_since = None
                k = 1.0 - np.exp(-dt / self.drift_tau_s) if dt > 0 else 0.0
                self.anchor += k * (med - self.anchor)
        if self.pos is None:
            return None
        # Critically damped spring toward the anchor (semi-implicit Euler, substeps)
        n = max(1, int(np.ceil(dt / 0.008)))
        h = dt / n
        for _ in range(n):
            acc = self.omega ** 2 * (self.anchor - self.pos) - 2 * self.omega * self.vel
            self.vel += acc * h
            self.pos += self.vel * h
        return self.pos.copy()


def summarize(errors) -> dict:
    e = np.asarray(errors, dtype=np.float64)
    if e.size == 0:
        return {"n": 0}
    return {"n": int(e.size), "mean": float(e.mean()), "median": float(np.median(e)),
            "std": float(e.std()), "p95": float(np.percentile(e, 95)), "max": float(e.max())}


class EvalLogger:
    """Per-trial CSV + summary JSON for the held-out evaluation."""

    FIELDS = ["trial", "target_x", "target_y", "pred_x", "pred_y", "err_px",
              "err_deg", "jitter_px", "distance_mm", "pitch_deg", "yaw_deg", "roll_deg",
              "n_frames", "n_calib", "model"]

    def __init__(self, geometry: ScreenGeometry, out_dir: str = "results"):
        self.geom = geometry
        self.out_dir = out_dir
        self.rows: list[dict] = []

    def add(self, target_xy, pred_xy, distance_mm: float, euler_deg=(0, 0, 0),
            n_frames: int = 1, n_calib: int = 0, model: str = "",
            jitter_px: float = 0.0) -> dict:
        """jitter_px: RMS spread of per-frame predictions around their mean
        (precision), as opposed to err_px (accuracy of the mean)."""
        err_px = float(np.linalg.norm(np.asarray(pred_xy) - np.asarray(target_xy)))
        err_deg = self.geom.angular_error_deg(pred_xy, target_xy, distance_mm)
        row = {"trial": len(self.rows), "target_x": float(target_xy[0]),
               "target_y": float(target_xy[1]), "pred_x": float(pred_xy[0]),
               "pred_y": float(pred_xy[1]), "err_px": err_px, "err_deg": err_deg,
               "jitter_px": float(jitter_px), "distance_mm": float(distance_mm),
               "pitch_deg": float(euler_deg[0]), "yaw_deg": float(euler_deg[1]),
               "roll_deg": float(euler_deg[2]), "n_frames": n_frames,
               "n_calib": n_calib, "model": model}
        self.rows.append(row)
        return row

    def summary(self) -> dict:
        return {"pixel_error": summarize([r["err_px"] for r in self.rows]),
                "angular_error_deg": summarize([r["err_deg"] for r in self.rows]),
                "jitter_px": summarize([r["jitter_px"] for r in self.rows])}

    def save(self, tag: Optional[str] = None) -> tuple[str, str]:
        os.makedirs(self.out_dir, exist_ok=True)
        tag = tag or time.strftime("%Y%m%d_%H%M%S")
        csv_path = os.path.join(self.out_dir, f"eval_{tag}.csv")
        json_path = os.path.join(self.out_dir, f"eval_{tag}_summary.json")
        with open(csv_path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=self.FIELDS)
            w.writeheader()
            w.writerows(self.rows)
        summ = self.summary()
        summ["screen"] = {"w_px": self.geom.width_px, "h_px": self.geom.height_px,
                          "w_mm": self.geom.width_mm, "h_mm": self.geom.height_mm}
        with open(json_path, "w") as fh:
            json.dump(summ, fh, indent=2)
        return csv_path, json_path


# --------------------------------------------------------------------------- #
# Self-test with synthetic data:  python gaze_mapper.py
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    rng = np.random.default_rng(0)
    W, H = 1920, 1080

    def synth(n_targets, frames_per_target=4, outlier_frac=0.0):
        """On-screen targets + head poses -> the eye features a made-up forward
        model implies, with per-frame landmark noise. Several frames per target
        (same group), like the exam produces."""
        X, Y, G = [], [], []
        for g in range(n_targets):
            tgt = np.array([rng.uniform(0, W), rng.uniform(0, H)])
            rvec = rng.normal(0, 0.08, 3)
            tvec = np.array([rng.normal(0, 30), rng.normal(0, 20), rng.normal(550, 50)])
            s = tvec[2] / 550
            ix = (tgt[0] - W / 2 - 2200 * rvec[1] - 3 * tvec[0]) / (4500 * s)
            iy = (tgt[1] - H / 2 - 2200 * rvec[0] - 3 * tvec[1]) / (9000 * s)
            for _ in range(frames_per_target):
                lid = 0.12 - 1.5 * iy
                eye = np.array([ix, iy, lid, ix, iy, lid]) + rng.normal(0, 0.004, 6)
                r = rvec + rng.normal(0, 0.01, 3)
                t = tvec + rng.normal(0, 3, 3)
                y = tgt if rng.random() > outlier_frac else rng.uniform(0, [W, H])
                X.append(np.concatenate([eye, r, t])); Y.append(y); G.append(g + 1)
        return X, Y, G

    Xtr, Ytr, Gtr = synth(60, outlier_frac=0.03)
    Xte, Yte, _ = synth(200, frames_per_target=1)
    for n_t in (5, 15, 30, 60):
        gm = GazeMapper(W, H)
        k = 4 * n_t
        t0 = time.perf_counter()
        gm.add_samples(Xtr[:k], Ytr[:k], Gtr[:k])
        dt = (time.perf_counter() - t0) * 1e3
        err = np.mean(np.linalg.norm(gm.predict_batch(Xte) - np.vstack(Yte), axis=1))
        print(f"{n_t:3d} targets  {gm.status_text():55s} test {err:6.1f}px "
              f"outliers {gm.cv_stats['outliers'] if gm.cv_stats else 0:2d}  fit {dt:5.0f}ms")
    print("suggest:", gm.suggest_targets(4))

    gm.save("_selftest.npz")
    gm2 = GazeMapper(2560, 1440)
    print("reloaded", gm2.load("_selftest.npz"), "samples;", gm2.status_text())
    os.remove("_selftest.npz")
