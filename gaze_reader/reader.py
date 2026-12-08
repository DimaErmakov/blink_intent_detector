"""
reader.py
---------
Gaze-driven book reader.

  * Auto-scroll: when the (stabilized) gaze stays in the bottom 20% of the
    screen, the text scrolls up smoothly so the next lines come to you. Speed
    ramps with how deep into the zone you look, and eases in and out (no jerks).
    A short dwell is required first, and it stops as soon as your gaze moves
    back up (with hysteresis), so a quick glance down does nothing.
  * Page turn: an INTENTIONAL blink (classified by the intentional-vs-
    unintentional blink detector) turns to the next page with a slide
    animation. Natural blinks are ignored.

Book text: pass your own copy with --book path/to/book.txt or .epub (an ebook
you own, exported to a DRM-free format). Without one, a short built-in
placeholder text is shown. No book text is bundled with this project.
"""

from __future__ import annotations

import html
import math
import re
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_TRIPLEX
BG = (24, 22, 20)
INK = (215, 220, 225)
DIM = (95, 95, 95)
ACCENT = (90, 200, 255)

PLACEHOLDER = """No book loaded yet

Start the app with --book followed by the path to your own copy of the book, as a plain text (.txt) or DRM-free ebook (.epub) file. For example: python main.py --load --book "C:\\Books\\my_book.epub". The reader will lay it out in pages right here.

How reading works. Read normally. When your eyes reach the lower part of the screen, the text glides upward on its own so the next lines come to meet you. Look back up and it eases to a stop. You never need to touch the keyboard.

Turning pages. When you reach the end of a page, blink on purpose: a slow, deliberate blink. A classifier trained to tell intentional blinks from natural ones decides, so your ordinary blinking while reading will not flip anything.

The rest of this placeholder is filler text so you can try the scrolling before loading a real book.

The observatory sat on the ridge like a held breath. Every night the dome opened a little after sunset, and every night Ines climbed the forty-two steps with a thermos and a notebook whose pages were mostly crossed-out numbers. The instrument did not care about her doubts. It turned, it tracked, it listened.

On the third night of the cold snap the readings changed. Nothing dramatic, just a faint regular pulse buried under the noise like a heartbeat heard through a wall. She checked the cables, the cooling system, the software. She checked them again. The pulse was still there at dawn, patient and unhurried, as if it had all the time in the world and expected her to take her time as well.

She did not tell anyone for a week. Partly because she wanted to be sure, and partly because once she told someone it would stop being hers. In that week she learned the rhythm of it by heart: three quick beats, a pause, then a long slow one, repeating with a precision no star she knew could manage.

When she finally wrote the email, she rewrote the first sentence eleven times. In the end she sent only a single line and a file of numbers, and then she went outside and watched the sky turn from black to grey to the pale washed blue of an ordinary morning, waiting for the world to answer.

The answer came faster than she expected, and it was not the one she had prepared for. The reply asked her to stay where she was, to keep recording, and to tell no one else. By noon two cars she did not recognize were parked at the bottom of the ridge, and the people who got out of them were already looking up at the dome.

Keep reading to test the scrolling, or blink deliberately to turn the page."""


# --------------------------------------------------------------------------- #
# Book loading
# --------------------------------------------------------------------------- #
def _to_ascii(s: str) -> str:
    """OpenCV's Hershey fonts are ASCII-only: map typographic characters."""
    table = {"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2014": " - ",
             "\u2013": "-", "\u2026": "...", "\u00a0": " ", "\u2022": "*"}
    for k, v in table.items():
        s = s.replace(k, v)
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")


def _html_to_paragraphs(markup: str) -> list[str]:
    markup = re.sub(r"(?is)<(script|style|head).*?</\1>", " ", markup)
    markup = re.sub(r"(?i)<br\s*/?>", "\n", markup)
    markup = re.sub(r"(?i)</(p|div|h[1-6]|li|blockquote)>", "\n\n", markup)
    text = html.unescape(re.sub(r"<[^>]+>", " ", markup))
    paras = [re.sub(r"[ \t\r\f\v]+", " ", p).strip() for p in re.split(r"\n\s*\n", text)]
    return [p for p in paras if p]


def load_epub(path: Path) -> list[str]:
    with zipfile.ZipFile(path) as z:
        container = ET.fromstring(z.read("META-INF/container.xml"))
        opf_path = next(el.attrib["full-path"] for el in container.iter()
                        if el.tag.endswith("rootfile"))
        opf = ET.fromstring(z.read(opf_path))
        base = str(Path(opf_path).parent).replace("\\", "/")
        manifest = {el.attrib["id"]: el.attrib["href"] for el in opf.iter()
                    if el.tag.endswith("item") and "href" in el.attrib}
        spine = [el.attrib["idref"] for el in opf.iter() if el.tag.endswith("itemref")]
        paras = []
        for idref in spine:
            href = manifest.get(idref)
            if not href:
                continue
            name = f"{base}/{href}" if base not in ("", ".") else href
            try:
                paras += _html_to_paragraphs(z.read(name).decode("utf-8", "replace"))
            except KeyError:
                continue
        return paras


def load_book(path: Optional[str]) -> tuple[str, list[str]]:
    """(title, paragraphs). Falls back to the placeholder text."""
    if path:
        p = Path(path)
        try:
            if p.suffix.lower() == ".epub":
                paras = load_epub(p)
            else:
                raw = p.read_text(encoding="utf-8", errors="replace")
                paras = [re.sub(r"\s+", " ", x).strip() for x in re.split(r"\n\s*\n", raw)]
                paras = [x for x in paras if x]
            if paras:
                return p.stem, [_to_ascii(x) for x in paras]
            print(f"[reader] no text found in {p}")
        except Exception as exc:
            print(f"[reader] could not load {p}: {exc}")
    paras = [x.strip() for x in PLACEHOLDER.split("\n\n")]
    return "placeholder", paras


# --------------------------------------------------------------------------- #
# Reader
# --------------------------------------------------------------------------- #
class Reader:
    ZONE_FRAC = 0.20          # bottom 20% of the screen triggers scrolling
    EXIT_FRAC = 0.30          # ... and it keeps going until gaze rises above this (hysteresis)
    DWELL_S = 0.30            # gaze must stay in the zone this long before scrolling starts
    EASE_S = 0.35             # velocity easing time constant (smooth start/stop)
    TURN_S = 0.45             # page-turn animation

    def __init__(self, W: int, H: int, book_path: Optional[str] = None):
        self.W, self.H = W, H
        self.title, paras = load_book(book_path)
        self.scale = max(0.6, H / 1300.0)                  # ~ readable on any resolution
        (_, th), base = cv2.getTextSize("Hg", FONT, self.scale, 1)
        self.line_h = int((th + base) * 1.9)
        self.col_w = int(min(W * 0.62, 70 * cv2.getTextSize("n", FONT, self.scale, 1)[0][0]))
        self.x0 = (W - self.col_w) // 2
        self.top = int(H * 0.10)
        self.thick = 1 if self.scale < 1.2 else 2
        lines = self._wrap(paras)
        # A page = about two screens of text, so scrolling happens within a page
        visible = max(5, int((H * 0.80 - self.top) / self.line_h))
        self.page_lines = visible * 2
        self.pages = [lines[i:i + self.page_lines] for i in range(0, len(lines), self.page_lines)]
        self.page = 0
        self.scroll = 0.0
        self.vel = 0.0
        self.in_zone_since: Optional[float] = None
        self.scrolling = False
        self.t: Optional[float] = None
        self.turn_t: Optional[float] = None
        self.turn_from: Optional[int] = None
        self.note = ("", 0.0)
        self.finished = False

    # ---------------------------------------------------------------- layout
    def _wrap(self, paras: list[str]) -> list[Optional[str]]:
        """Word-wrap to the column width; None = blank line between paragraphs."""
        cache: dict = {}

        def width(s):
            if s not in cache:
                cache[s] = cv2.getTextSize(s, FONT, self.scale, self.thick)[0][0]
            return cache[s]

        space = width(" ")
        out: list = []
        for p in paras:
            line, lw = "", 0
            for word in p.split(" "):
                ww = width(word)
                if line and lw + space + ww > self.col_w:
                    out.append(line)
                    line, lw = word, ww
                else:
                    line = f"{line} {word}" if line else word
                    lw = lw + space + ww if lw else ww
            if line:
                out.append(line)
            out.append(None)
        return out

    def _max_scroll(self, page: int) -> float:
        content = len(self.pages[page]) * self.line_h
        return max(0.0, content - (self.H * 0.78 - self.top))

    # ---------------------------------------------------------------- input
    def next_page(self, t: float, reason: str = "") -> None:
        if self.turn_t is not None:
            return
        if self.page >= len(self.pages) - 1:
            self.note = ("End of book", t + 2.0)
            return
        self.turn_from, self.turn_t = self.page, t
        self.page += 1
        self.scroll, self.vel = 0.0, 0.0
        self.scrolling, self.in_zone_since = False, None
        if reason:
            self.note = (reason, t + 1.2)

    def on_blink(self, event: dict, t: float) -> None:
        if event["intentional"]:
            self.next_page(t, "page turned (intentional blink)")
        else:
            self.note = (f"natural blink ignored", t + 0.8)

    def update(self, gaze: Optional[np.ndarray], t: float) -> None:
        dt = 0.0 if self.t is None else min(max(t - self.t, 0.0), 0.1)
        self.t = t
        if self.turn_t is not None and t - self.turn_t >= self.TURN_S:
            self.turn_t = None
        zone_top = self.H * (1 - self.ZONE_FRAC)
        exit_y = self.H * (1 - self.EXIT_FRAC)
        target_v = 0.0
        if gaze is not None and self.turn_t is None:
            gy = gaze[1]
            if gy >= zone_top:
                self.in_zone_since = self.in_zone_since or t
                if t - self.in_zone_since >= self.DWELL_S:
                    self.scrolling = True
            elif gy < exit_y:
                self.in_zone_since, self.scrolling = None, False
            if self.scrolling:
                depth = float(np.clip((gy - exit_y) / (self.H - exit_y), 0.0, 1.0))
                # 1.2 lines/s at the zone edge up to ~4 lines/s at the very bottom
                target_v = self.line_h * (1.2 + 2.8 * depth ** 1.5)
        else:
            self.in_zone_since = None
        k = 1 - math.exp(-dt / self.EASE_S) if dt > 0 else 0.0
        self.vel += k * (target_v - self.vel)
        self.scroll = float(np.clip(self.scroll + self.vel * dt, 0.0, self._max_scroll(self.page)))
        if self.scroll >= self._max_scroll(self.page) - 1:
            self.vel = min(self.vel, 0.0)

    # ---------------------------------------------------------------- drawing
    def _draw_page(self, img, page: int, scroll: float, y_shift: float, alpha: float):
        y = self.top - scroll + y_shift
        color = tuple(int(c * alpha + b * (1 - alpha)) for c, b in zip(INK, BG))
        for line in self.pages[page]:
            if line is not None and self.top * 0.5 < y < self.H + self.line_h:
                cv2.putText(img, line, (self.x0, int(y)), FONT, self.scale, color, self.thick,
                            cv2.LINE_AA)
            y += self.line_h

    def draw(self, img, gaze: Optional[np.ndarray], t: float, blink_status: str):
        img[:] = BG
        if self.turn_t is not None:
            u = min((t - self.turn_t) / self.TURN_S, 1.0)
            e = 1 - (1 - u) ** 3
            self._draw_page(img, self.turn_from, self._max_scroll(self.turn_from),
                            -e * self.H * 0.35, 1 - e)
            self._draw_page(img, self.page, 0.0, (1 - e) * self.H * 0.35, e)
        else:
            self._draw_page(img, self.page, self.scroll, 0.0, 1.0)
        # Fade text out at the top edge (it scrolls away under a soft band)
        band = int(self.top * 0.9)
        if band > 0:
            ramp = np.linspace(1.0, 0.0, band)[:, None, None]
            img[:band] = (img[:band] * (1 - ramp) + np.array(BG) * ramp).astype(np.uint8)
        # Subtle scroll-zone hint at the bottom; brightens while scrolling
        zone_top = int(self.H * (1 - self.ZONE_FRAC))
        level = min(1.0, self.vel / (self.line_h * 2.0)) if self.vel > 0 else 0.0
        if level > 0.02:
            cv2.line(img, (self.x0, zone_top), (self.x0 + self.col_w, zone_top),
                     tuple(int(c * 0.5 * level) for c in ACCENT), 1, cv2.LINE_AA)
        f = cv2.FONT_HERSHEY_SIMPLEX
        s = max(0.5, self.scale * 0.45)
        cv2.putText(img, f"{self.title}   page {self.page + 1} / {len(self.pages)}",
                    (self.x0, int(self.top * 0.45)), f, s, DIM, 1, cv2.LINE_AA)
        cv2.putText(img, f"blink: {blink_status}", (self.W - int(260 * s / 0.5), int(self.top * 0.45)),
                    f, s, DIM, 1, cv2.LINE_AA)
        at_end = self.turn_t is None and self.scroll >= self._max_scroll(self.page) - 1
        if at_end and self.page < len(self.pages) - 1:
            msg = "end of page - blink deliberately to turn"
            (tw, _), _ = cv2.getTextSize(msg, f, s, 1)
            cv2.putText(img, msg, ((self.W - tw) // 2, self.H - 30), f, s, ACCENT, 1, cv2.LINE_AA)
        if t < self.note[1]:
            (tw, _), _ = cv2.getTextSize(self.note[0], f, s, 1)
            cv2.putText(img, self.note[0], ((self.W - tw) // 2, self.H - 60), f, s, DIM, 1,
                        cv2.LINE_AA)
