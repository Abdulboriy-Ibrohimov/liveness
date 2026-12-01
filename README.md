# Face liveness (REAL / FAKE) - CSAI-3210 Assignment 2

Transfer learning on ImageNet-pretrained MobileNetV3-small. Phone camera stream -> face detector (MediaPipe) -> model -> REAL/FAKE.

## Setup
```
pip install torch torchvision opencv-python mediapipe numpy matplotlib
```
Phone (Android): install **IP Webcam**, start the server, phone and laptop on the same Wi-Fi.
Stream URL: `http://<phone-ip>:8080/video`. Use ~720p to keep the stream fast.

## Data (private, never commit: see .gitignore)
Own data, recorded from the stream with the same pipeline as the demo:
```
python record.py --url http://<ip>:8080/video --person ali --cls real   --seconds 40
python record.py --url ...                    --person ali --cls print  --seconds 40
python record.py --url ...                    --person ali --cls screen --seconds 40
python record.py --url ...                    --person ali --cls replay --seconds 40
```
`--person` is the identity of the face shown, also for fakes.
Classmates' shared photos/videos: put them in `data/raw/<person>/<cls>/` and run `python prepare.py`.

## Train
```
python train.py --data data/crops --test person_a person_b --val person_c
```
Outputs: `model.pt` (weights + threshold), `results.json`, `confusion_matrix.png`, `failures/`, `split.json`.

## Demo
```
python demo.py --url http://<ip>:8080/video
```

## AI disclosure
Code was written with help from an AI assistant (Claude); I can explain every part.