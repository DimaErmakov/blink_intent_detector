# Gaze Reader: webcam gaze estimation + intentional-blink page turns

Read a book hands-free on a laptop. A webcam tracks where you look; looking at the
bottom of the screen scrolls the text, and an **intentional blink** (classified by
this repo's blink detector, `run_demo.py`) turns the page.

## Quick start (copy & paste)

```
python main.py --camera 1 --screen-mm 344 194 --load --book "C:\Users\ww175\CS 543\Final Project\Project Mary Hail.epub"
```

Change it for your machine:
- `--camera 1`: webcam index (`0` is usually the built-in camera).
- `--screen-mm 344 194`: your screen's visible width and height in mm.
- `--book "..."`: path to **your own** copy of a book (`.txt` or DRM-free `.epub`).
  Books are not included in the repo; `*.epub` and `*.txt` are git-ignored.
- `--load` is no longer needed (calibration always runs) but is harmless.

Run it from inside `gaze_reader/` with the gaze venv activated (setup below).

## What happens when you run it

1. **Positioning**: a camera preview and a distance bar. Sit about an arm's length
   away and press SPACE once the bar is green.
2. **Calibration games** (about 2.5 min, SPACE to start each). They train the gaze
   model for this session:
   - Star Catch: look at stars on a grid.
   - Pong: follow the ball.
   - Whack-a-Mole: look at moles along the screen edges.
   - Bubble Pop: bubbles appear where the model is weakest and pop when you look at them.
3. **Reader**: with `--book`, the end screen leads straight into the book.
   - Look at the **bottom 20%** of the screen and the text scrolls smoothly.
   - **Blink on purpose** to turn the page. Natural blinks are ignored.
   - SPACE also turns the page; ESC leaves the reader; Q quits.

## Setup (two virtual environments)

The gaze app and the blink classifier need different package versions
(MediaPipe 0.10.21 + numpy<2 vs. TensorFlow + numpy 2), so each has its own venv.
The gaze app starts the blink classifier as a background helper process
automatically.

```
# 1) Blink detector venv (repo root, same as the main README)
cd intentional_vs_unintentional_blinking_detector
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt mediapipe opencv-python
deactivate

# 2) Gaze app venv
cd gaze_reader
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py --camera 1 --screen-mm 344 194 --book "path\to\your\book.epub"
```

`blink_client.py` finds the blink venv automatically: it looks for `venv/` or
`.venv/` in the repo root, then a sibling `blink_detector_venv/`. To point it
somewhere else, set `BLINK_PYTHON` (path to that venv's `python.exe`) or
`BLINK_REPO`. If the helper can't start, a fallback treats a 0.35-1.5 s blink as
intentional, so the reader still works.

## Files

| File | What it does |
|---|---|
| `main.py` | App entry point: camera loop, calibration, red-dot view, reader |
| `face_tracker.py` | MediaPipe Face Mesh landmarks, iris/eyelid features, head pose (solvePnP), blink (EAR) gating |
| `gaze_mapper.py` | Gaze model: eye-polynomial + head-pose ridge regression with an RBF kernel-ridge residual stage, grouped CV model selection, outlier trimming; `GazeStabilizer` fixation-aware smoothing |
| `exam.py` | Positioning step and the four calibration games |
| `reader.py` | Book loading (.txt/.epub), page layout, gaze auto-scroll, blink page turns |
| `blink_client.py` | Runs the blink classifier helper, streams eye landmarks to it, filters its results |
| `blink_bridge.py` | Runs inside the blink venv; imports the unmodified `run_demo.py` and applies its blink detection |

The blink detector code in the repo root is used as-is: `blink_bridge.py` imports
`run_demo.py` and calls its functions (`load_model`, `calculate_eye_metrics`,
`extract_blink_window`, `classify_blink`). The only difference from the demo is
that the gaze app owns the webcam and sends it the eye landmarks.

## Notes

- Each run writes `calibration.npz` (the previous one is kept as `calibration_prev.npz`)
  and a quality log in `results/`. These are per-person and git-ignored.
- `python main.py --skip-calibration --book ...` reuses the last calibration.
  Use it only for quick testing; accuracy is best when you recalibrate each session.
