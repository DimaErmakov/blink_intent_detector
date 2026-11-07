# intentional_vs_unintentional_blinking_detector

https://docs.google.com/document/d/1P0uY2-LvyiA76lLpKUI9jIDIRMu1eXUE9TBHjtX0h9k/edit?usp=sharing

https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker

the password for the dataset is "someone"
must rename dataset to TSC and have it in archives folder
pip freeze > requirements.txt

cd .\InceptionTime\
python main.py InceptionTime
uses different kernel sizes (receptive feilds) to get different scopes of eye, cornel, then eye, then face

python main.py InceptionTime_kroumpas "..\datasets\kroumpas_dataset.tsv" --epochs 1
