"""
main.py
-------
Real-time webcam gaze estimation.

    python main.py --screen-mm 344 194     # physical panel size in mm (recommended)
    python main.py --book my_book.epub     # calibrate, then read your own book (.txt / .epub)
    python main.py --skip-calibration      # testing only: reuse calibration.npz

The calibration games run EVERY time (lighting, posture and camera position
change between sessions). With --book, finishing them opens the reader.

Flow: positioning -> calibration games, SPACE to start each (Star Catch -> Pong ->
Whack-a-Mole -> Bubble Pop, about 2.5 min) -> menu: red gaze dot or the reader.

Reader: looking at the bottom 20% of the screen scrolls smoothly; an INTENTIONAL
blink (intentional_vs_unintentional_blinking_detector, run in its own venv via
blink_client.py / blink_bridge.py) turns the page.

Keys:  R  gaze reader (ESC to leave it)
       Q / ESC  quit
"""

from __future__ import annotations

import argparse
import ctypes
import os
import sys
import time

import cv2
import numpy as np

from exam import Exam, ExamContext, Frame
from face_tracker import FaceTracker
from gaze_mapper import GazeMapper, GazeStabilizer, ScreenGeometry
from blink_client import BlinkClient
from reader import Reader

WIN = "Gaze Estimation"
BG = (18, 18, 18)
RED, GRAY = (40, 40, 255), (90, 90, 90)
HINT_S = 10.0


def enable_dpi_awareness() -> None:
    """Real (unscaled) pixels on Windows so the canvas maps 1:1 to the screen."""
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def detect_monitor(index):
    """(x, y, w, h, width_mm, height_mm); mm may be None if unknown."""
    try:
        from screeninfo import get_monitors
        mons = get_monitors()
        m = mons[index] if index is not None else next(
            (m for m in mons if getattr(m, "is_primary", False)), mons[0])
        return m.x, m.y, m.width, m.height, m.width_mm or None, m.height_mm or None
    except Exception:
        if sys.platform == "win32":
            u32 = ctypes.windll.user32
            return 0, 0, u32.GetSystemMetrics(0), u32.GetSystemMetrics(1), None, None
        return 0, 0, 1920, 1080, None, None


class GazeApp:
    def __init__(self, args):
        enable_dpi_awareness()
        mx, my, self.W, self.H, wmm, hmm = detect_monitor(args.monitor)
        if args.screen_mm:
            wmm, hmm = args.screen_mm
        if not wmm or not hmm:
            k = 15.6 * 25.4 / np.hypot(self.W, self.H)        # assume a 15.6" panel
            wmm, hmm = self.W * k, self.H * k
        self.geom = ScreenGeometry(self.W, self.H, float(wmm), float(hmm))

        backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
        self.cap = cv2.VideoCapture(args.camera, backend)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.cap.isOpened():
            sys.exit(f"Could not open camera {args.camera}")

        self.tracker = FaceTracker(eye_ema_alpha=None, head_ema_alpha=0.5)
        self.mapper = GazeMapper(self.W, self.H)
        # Fixation radius ~2 deg of visual angle: jitter inside it is ignored.
        self.stab = GazeStabilizer(fix_radius_px=max(70.0, 2.0 * self.geom.px_per_deg))
        self.calib_path = args.calib_file
        self.book_path = args.book
        # Start the blink classifier now: TensorFlow takes a few seconds to load,
        # so it's ready long before calibration ends.
        self.blink = BlinkClient()

        self.exam: Exam | None = None
        self.reader: Reader | None = None
        self.ctx: ExamContext | None = None
        self.dot = None
        self.hint_until = 0.0

        cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
        cv2.moveWindow(WIN, mx, my)
        cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        self.canvas = np.empty((self.H, self.W, 3), np.uint8)

        if args.load:
            print("[info] --load no longer skips calibration: the games run every session. "
                  "(Use --skip-calibration only for quick testing.)")
        if args.skip_calibration and os.path.exists(self.calib_path):
            try:
                self.mapper.load(self.calib_path)
                print(f"[info] loaded {self.calib_path}: {self.mapper.status_text()}")
            except Exception as exc:
                print(f"[warn] could not load calibration ({exc}); recalibrating")
        if self.mapper.is_ready:
            self.hint_until = time.time() + HINT_S
            if self.book_path:
                self.open_reader()
        else:
            self.ctx = ExamContext(self.W, self.H, self.geom, self.mapper,
                                   has_book=bool(self.book_path))
            self.exam = Exam(self.ctx, on_finish=self._calibration_done)

    def _calibration_done(self):
        try:
            if os.path.exists(self.calib_path):      # keep the previous calibration
                os.replace(self.calib_path, self.calib_path.replace(".npz", "_prev.npz"))
            self.mapper.save(self.calib_path)
        except Exception as exc:
            print(f"[warn] could not save calibration: {exc}")
        self.stab.reset()

    # ------------------------------------------------------------------ input
    def handle_key(self, key: int) -> bool:
        ch = key & 0xFF
        if self.exam is not None:
            if ch == ord("q"):
                return False
            self.exam.on_key(key, time.time())
            if self.exam.finished:
                if self.exam.choice == "read" or self.book_path:
                    self.open_reader()
                else:
                    self.hint_until = time.time() + HINT_S
                self.exam = None
            return True
        if self.reader is not None:
            if ch == 27:
                self.reader = None
                self.hint_until = time.time() + HINT_S
            elif ch == ord("q"):
                return False
            elif ch == 32:                        # manual fallback page turn
                self.reader.next_page(time.time())
            return True
        if ch in (27, ord("q")):
            return False
        if ch == ord("r") and self.mapper.is_ready:
            self.open_reader()
        return True

    def open_reader(self):
        if self.reader is None:
            self._reader_obj = getattr(self, "_reader_obj", None) or Reader(
                self.W, self.H, self.book_path)
        self.reader = self._reader_obj            # resume on the same page

    # ------------------------------------------------------------------ drawing
    def draw(self, face_ok: bool, eyes_ok: bool, now: float):
        c = self.canvas
        if self.reader is not None:
            self.reader.draw(c, self.dot, now, self.blink.status)
            return
        c[:] = BG
        if self.exam is not None:
            self.exam.draw(c, now, face_ok)
            return
        if self.dot is not None:
            col = RED if (face_ok and eyes_ok) else GRAY
            p = (int(self.dot[0]), int(self.dot[1]))
            cv2.circle(c, p, 26, tuple(v // 4 for v in col), -1, cv2.LINE_AA)
            cv2.circle(c, p, 12, col, -1, cv2.LINE_AA)
        if now < self.hint_until:
            fade = min(1.0, (self.hint_until - now) / 1.5)
            col = tuple(int(v * fade) for v in (210, 210, 210))
            msg = "R  gaze reader        Q  quit"
            (tw, _), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 1)
            cv2.putText(c, msg, ((self.W - tw) // 2, self.H - 40), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, col, 1, cv2.LINE_AA)

    # ------------------------------------------------------------------ loop
    def run(self):
        try:
            while True:
                ok, frame = self.cap.read()
                if not ok:
                    print("[error] camera read failed")
                    break
                now = time.time()
                feats = self.tracker.process(frame)
                fv = feats.feature_vector()
                if self.ctx is not None and self.ctx.ear_threshold:
                    self.tracker.ear_threshold = self.ctx.ear_threshold   # per-user blink cutoff
                valid = feats.face_found and feats.eyes_valid
                self.blink.feed(now, feats.landmarks_px if feats.face_found else None,
                                frame.shape[1], frame.shape[0], feats.is_blinking)

                raw = self.mapper.predict(fv) if (valid and self.mapper.is_ready) else None
                if self.exam is None:
                    self.dot = self.stab.update(raw, now)

                if self.exam is not None:
                    eye_px, face_c = 0.0, (0.5, 0.5)
                    if feats.face_found:
                        lm, fw = feats.landmarks_px, frame.shape[1]
                        eye_px = 0.5 * (np.linalg.norm(lm[33] - lm[133]) +
                                        np.linalg.norm(lm[362] - lm[263])) * 1280.0 / fw
                        face_c = (1.0 - lm[1][0] / fw, lm[1][1] / frame.shape[0])  # mirrored
                    self.exam.update(Frame(now, fv, valid, raw, feats.head_distance_mm,
                                           feats.euler_deg, feats.rvec.copy(),
                                           feats.tvec.copy(), eye_px, face_c, feats.ear,
                                           feats.face_found),
                                     feats.face_found)
                    if self.exam.state == "setup":
                        self.exam.preview = cv2.flip(self.tracker.draw_debug(frame, feats), 1)
                events = self.blink.poll()
                for e in events:
                    print(f"[blink] {e['label']} (conf {e['conf']:.2f}, {e['dur'] * 1000:.0f} ms, "
                          f"{e['source']}) -> {'TURN PAGE' if e['intentional'] else 'ignored'}")
                if self.reader is not None:
                    for e in events:
                        self.reader.on_blink(e, now)
                    self.reader.update(self.dot if valid else None, now)

                self.draw(feats.face_found, feats.eyes_valid, now)
                cv2.imshow(WIN, self.canvas)
                key = cv2.waitKey(1)
                if key != -1 and not self.handle_key(key):
                    break
                if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                    break
        finally:
            self.cap.release()
            self.tracker.close()
            self.blink.close()
            cv2.destroyAllWindows()


def parse_args():
    ap = argparse.ArgumentParser(description="Real-time webcam screen gaze estimation")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--monitor", type=int, default=None)
    ap.add_argument("--screen-mm", type=float, nargs=2, metavar=("W", "H"),
                    help="physical display size in mm")
    ap.add_argument("--calib-file", default="calibration.npz")
    ap.add_argument("--load", action="store_true",
                    help="(deprecated, ignored) calibration now always runs")
    ap.add_argument("--skip-calibration", action="store_true",
                    help="testing only: reuse calibration.npz instead of playing the games")
    ap.add_argument("--book", default=None, help="your own book file (.txt or .epub) for the reader")
    return ap.parse_args()


if __name__ == "__main__":
    GazeApp(parse_args()).run()
