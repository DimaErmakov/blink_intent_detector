"""
blink_bridge.py
---------------
Runs INSIDE the blink detector's own virtual environment (TensorFlow/Keras,
numpy 2, newer MediaPipe) as a helper process. It imports the unmodified
`run_demo.py` from the intentional_vs_unintentional_blinking_detector repo and
drives the same blink state machine as its `main()`, using that project's own
functions and constants:

    calculate_eye_metrics -> EAR threshold -> extract_blink_window -> classify_blink

The only difference from run_demo.main(): frames do not come from a camera it
opens itself (the gaze app owns the webcam). Instead, the gaze app streams the
needed face landmarks over stdin, one JSON object per line:

    {"t": 12.345, "w": 640, "h": 360, "lm": {"33": [x, y], ...}}   # normalized coords
    {"t": 12.378, "lm": null}                                       # no face this frame
    {"type": "quit"}

and gets JSON lines back on stdout:

    {"type": "ready", "indices": [...]}                 # landmark ids it needs
    {"type": "blink", "label": "Voluntary Blink", "conf": 0.98, "start": t0, "end": t1}
    {"type": "skip", "start": t0, "end": t1}             # window too short

Usage (normally launched by blink_client.py):
    <blink venv python> blink_bridge.py <path to blink_detector repo>
"""

import json
import sys
from collections import deque
from pathlib import Path


class _Pt:
    """Stand-in for a MediaPipe landmark: run_demo only reads .x and .y."""
    __slots__ = ("x", "y")

    def __init__(self, x, y):
        self.x, self.y = x, y


def _emit(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def main():
    repo = Path(sys.argv[1]).resolve()
    sys.path.insert(0, str(repo))
    import run_demo as rd          # unmodified project code (constants + functions)

    model = rd.load_model()
    indices = sorted(set(rd.LEFT_EYE_LANDMARKS) | set(rd.RIGHT_EYE_LANDMARKS))
    _emit({"type": "ready", "indices": indices, "classes": list(rd.CLASS_NAMES)})

    history = deque()              # (timestamp, left_openness, right_openness)
    blink_active = False
    blink_start = 0.0

    for line in sys.stdin:
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        if msg.get("type") == "quit":
            break
        t = float(msg["t"])
        while history and history[0][0] < t - rd.HISTORY_S:
            history.popleft()
        lm = msg.get("lm")
        if not lm:
            blink_active = False   # face lost mid-blink: discard (same as run_demo)
            continue
        pts = {int(k): _Pt(v[0], v[1]) for k, v in lm.items()}
        w, h = msg["w"], msg["h"]
        left_open, left_ear = rd.calculate_eye_metrics(rd.LEFT_EYE_LANDMARKS, pts, w, h)
        right_open, right_ear = rd.calculate_eye_metrics(rd.RIGHT_EYE_LANDMARKS, pts, w, h)
        history.append((t, left_open, right_open))

        ear = (left_ear + right_ear) / 2.0
        if ear < rd.EAR_THRESHOLD and not blink_active:
            blink_active, blink_start = True, t
        elif ear >= rd.EAR_THRESHOLD and blink_active:
            blink_active = False
            left_vals, right_vals = rd.extract_blink_window(history, blink_start, t)
            if len(left_vals) < rd.MIN_WINDOW_FRAMES:
                _emit({"type": "skip", "start": blink_start, "end": t})
                continue
            label, conf, _ = rd.classify_blink(model, left_vals, right_vals)
            _emit({"type": "blink", "label": label, "conf": float(conf),
                   "start": blink_start, "end": t})


if __name__ == "__main__":
    main()
