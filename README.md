# intentional_vs_unintentional_blinking_detector

https://docs.google.com/document/d/1P0uY2-LvyiA76lLpKUI9jIDIRMu1eXUE9TBHjtX0h9k/edit?usp=sharing

https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker

the password for the dataset is "someone"
must rename dataset to TSC and have it in archives folder
pip freeze > requirements.txt

python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt

cd .\InceptionTime\
python main.py InceptionTime
uses different kernel sizes (receptive feilds) to get different scopes of eye, cornel, then eye, then face

python main.py InceptionTime_kroumpas "..\datasets\kroumpas_dataset.tsv" --epochs 1

# Compare the Inception module with a single-scale 1D convolution baseline.

# Both commands use the same data split and save results in separate folders.

python InceptionTime/main.py InceptionTime_kroumpas "datasets\kroumpas_dataset.tsv" --model inception --epochs 1
python InceptionTime/main.py InceptionTime_kroumpas "datasets\kroumpas_dataset.tsv" --model onedconv --epochs 1

# Gaze Reader (webcam gaze estimation + intentional-blink page turns)

See [gaze_reader/README.md](gaze_reader/README.md) for setup. Quick start, from inside `gaze_reader/`:

```
python main.py --camera 1 --screen-mm 344 194 --load --book "C:\Users\ww175\CS 543\Final Project\Project Mary Hail.epub"
```

Replace the book path with your own copy of a book (books are not included in the repo).
