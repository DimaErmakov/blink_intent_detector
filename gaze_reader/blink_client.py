"""
blink_client.py
---------------
Gaze-app side of the intentional-blink integration. Starts blink_bridge.py in
the blink detector's own virtual environment, streams eye landmarks to it every
frame, and turns its classifications into "intentional blink" events.

Robustness on top of the classifier:
  * An event is only accepted if THIS app's tracker (per-user EAR threshold)
    also saw the eyes closed during that interval. Looking at the bottom of the
    screen narrows the eyes, which can cross the detector's fixed 0.20 EAR
    threshold. That isn't a blink and must not turn a page.
  * Overlong "blinks" (> 1.5 s) are ignored (eyes resting / looking down).
  * If the helper can't start (venv missing, still loading), a simple fallback
    is used: a deliberate blink = eyes closed 0.35-1.5 s.
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

HERE = Path(__file__).resolve().parent
_EXE = "Scripts/python.exe" if sys.platform == "win32" else "bin/python"


def _find_repo() -> Path:
    """Blink detector repo: this folder's parent (gaze_reader/ inside the repo)
    or a sibling 'blink_detector' checkout. Override with BLINK_REPO."""
    for c in [os.environ.get("BLINK_REPO"), HERE.parent, HERE.parent / "blink_detector"]:
        if c and (Path(c) / "run_demo.py").exists():
            return Path(c)
    return HERE.parent


def _find_python(repo: Path) -> Path:
    """Python of the blink detector's own venv (TensorFlow). Override with BLINK_PYTHON."""
    cands = [os.environ.get("BLINK_PYTHON"), repo / "venv" / _EXE, repo / ".venv" / _EXE,
             repo.parent / "blink_detector_venv" / _EXE]
    for c in cands:
        if c and Path(c).exists():
            return Path(c)
    return repo / "venv" / _EXE


DEFAULT_REPO = _find_repo()
DEFAULT_PYTHON = _find_python(DEFAULT_REPO)
# run_demo used a default 640-wide webcam image; scale our coordinates to the
# same pixel units so its eye-openness values match what the model was trained on.
REF_WIDTH = 640.0
MAX_BLINK_S = 1.5
FALLBACK_MIN_S = 0.35


class BlinkClient:
    def __init__(self, python_exe: Path = DEFAULT_PYTHON, repo: Path = DEFAULT_REPO,
                 log_path: Path = HERE / "blink_helper.log"):
        self.status = "starting"          # starting | ready | fallback
        self.indices: list[int] = []
        self._events: "queue.Queue[dict]" = queue.Queue()
        self._closed_hist: deque = deque(maxlen=300)    # (t, our tracker says eyes closed)
        self._fb_start = None
        self.proc = None
        if not Path(python_exe).exists() or not (Path(repo) / "run_demo.py").exists():
            print(f"[blink] helper not found ({python_exe}, {repo}); using fallback")
            self.status = "fallback"
            return
        try:
            self._log = open(log_path, "w")
            flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
            env = dict(os.environ, TF_CPP_MIN_LOG_LEVEL="2", PYTHONUNBUFFERED="1")
            self.proc = subprocess.Popen(
                [str(python_exe), "-u", str(HERE / "blink_bridge.py"), str(repo)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._log,
                text=True, bufsize=1, creationflags=flags, env=env, cwd=str(repo))
            threading.Thread(target=self._reader, daemon=True).start()
        except Exception as exc:
            print(f"[blink] could not start helper ({exc}); using fallback")
            self.status = "fallback"

    # ------------------------------------------------------------------ helper I/O
    def _reader(self):
        for line in self.proc.stdout:
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            if msg.get("type") == "ready":
                self.indices = [int(i) for i in msg["indices"]]
                self.status = "ready"
                print("[blink] intentional-blink classifier ready")
            elif msg.get("type") == "blink":
                self._events.put(msg)
        if self.status != "fallback" and not getattr(self, "_closing", False):
            print("[blink] helper exited; using fallback (see blink_helper.log)")
            self.status = "fallback"

    def feed(self, t: float, landmarks_px, frame_w: int, frame_h: int, eyes_closed: bool):
        """Call every frame. landmarks_px: (478, 2) pixel coords or None."""
        self._closed_hist.append((t, bool(eyes_closed and landmarks_px is not None)))
        if self.status == "ready":
            if landmarks_px is None:
                msg = {"t": t, "lm": None}
            else:
                lm = {str(i): [float(landmarks_px[i][0]) / frame_w,
                               float(landmarks_px[i][1]) / frame_h] for i in self.indices}
                msg = {"t": t, "w": REF_WIDTH, "h": REF_WIDTH * frame_h / frame_w, "lm": lm}
            try:
                self.proc.stdin.write(json.dumps(msg) + "\n")
            except (BrokenPipeError, OSError, ValueError):
                self.status = "fallback"
        elif self.status == "fallback":
            self._fallback(t, eyes_closed and landmarks_px is not None)

    def _fallback(self, t, closed):
        if closed and self._fb_start is None:
            self._fb_start = t
        elif not closed and self._fb_start is not None:
            dur = t - self._fb_start
            self._events.put({"type": "blink", "start": self._fb_start, "end": t,
                              "label": "Voluntary Blink" if FALLBACK_MIN_S <= dur <= MAX_BLINK_S
                              else "Involuntary Blink", "conf": 0.0, "fallback": True})
            self._fb_start = None

    def _we_saw_closed(self, t0, t1) -> bool:
        return any(c for (t, c) in self._closed_hist if t0 - 0.05 <= t <= t1 + 0.05)

    def poll(self) -> list[dict]:
        """New blink events: {'intentional': bool, 'label', 'conf', 'dur', 'source'}."""
        out = []
        while True:
            try:
                e = self._events.get_nowait()
            except queue.Empty:
                break
            dur = e["end"] - e["start"]
            real = self._we_saw_closed(e["start"], e["end"]) and dur <= MAX_BLINK_S
            out.append({"intentional": real and e["label"] == "Voluntary Blink",
                        "label": e["label"] if real else "ignored (eyes narrowed, not closed)",
                        "conf": e.get("conf", 0.0), "dur": dur,
                        "source": "fallback" if e.get("fallback") else "model"})
        return out

    def close(self):
        self._closing = True
        if self.proc and self.proc.poll() is None:
            try:
                self.proc.stdin.write(json.dumps({"type": "quit"}) + "\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=2)
            except Exception:
                self.proc.kill()


if __name__ == "__main__":
    # Self-test: synthetic eyelids closing slowly (deliberate) vs quickly (natural).
    import numpy as np
    c = BlinkClient()
    t0 = time.time()
    while c.status == "starting" and time.time() - t0 < 120:
        time.sleep(0.2)
    print("status:", c.status, f"(startup {time.time() - t0:.1f}s)")

    def face(openness):
        lm = np.zeros((478, 2))
        for i, (x, y) in {33: (500, 300), 133: (560, 300), 362: (680, 300), 263: (740, 300),
                          363: (680, 300)}.items():
            lm[i] = (x, y)
        for top, bot, cx in ((159, 145, 520), (158, 153, 540), (386, 374, 700), (387, 373, 720),
                             (160, 144, 520), (385, 380, 700)):
            lm[top] = (cx, 300 - 10 * openness)
            lm[bot] = (cx, 300 + 10 * openness)
        return lm

    t = 100.0
    for name, close_s in (("slow deliberate", 0.6), ("quick natural", 0.12)):
        for k in range(30):                    # open
            c.feed(t, face(1.0), 1280, 720, False); t += 1 / 30
        n = max(2, int(close_s * 30))
        for k in range(n):                      # closed
            c.feed(t, face(0.05), 1280, 720, True); t += 1 / 30
        for k in range(15):
            c.feed(t, face(1.0), 1280, 720, False); t += 1 / 30
        time.sleep(1.0)
        for e in c.poll():
            print(f"  {name:16s} -> intentional={e['intentional']}  {e['label']} "
                  f"conf {e['conf']:.2f} dur {e['dur'] * 1000:.0f}ms [{e['source']}]")
    c.close()
