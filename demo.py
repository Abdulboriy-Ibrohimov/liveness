"""Live REAL/FAKE demo from the phone stream.

  python demo.py --url http://192.168.1.50:8080/video
Press q to quit.
"""
import argparse
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models

from common import Grabber, crop_face, detect_face, to_tensor

ap = argparse.ArgumentParser()
ap.add_argument("--url", required=True)
ap.add_argument("--model", default="model.pt")
ap.add_argument("--window", type=int, default=5, help="frames averaged before showing an answer")
ap.add_argument("--thr", type=float, default=None, help="override saved threshold")
args = ap.parse_args()

ck = torch.load(args.model, map_location="cpu")
thr = args.thr if args.thr is not None else ck["thr"]
model = models.mobilenet_v3_small()
model.classifier[3] = nn.Linear(model.classifier[3].in_features, 2)
model.load_state_dict(ck["state_dict"])
model.eval()
print("threshold:", thr)

g = Grabber(args.url)
while g.read() is None:
    time.sleep(0.1)

hist = []
shown = None
while True:
    f = g.read()
    view = f.copy()
    box = detect_face(f)
    if box is None:
        hist.clear()
        shown = None
        label, color = "NO FACE", (160, 160, 160)
    else:
        with torch.no_grad():
            p = torch.softmax(model(to_tensor(crop_face(f, box))), 1)[0, 1].item()
        hist.append(p)
        hist = hist[-args.window:]
        x, y, w, h = box
        if len(hist) < args.window:
            label, color = "...", (0, 255, 255)
        else:
            shown = "REAL" if np.mean(hist) >= thr else "FAKE"
            label, color = shown, ((0, 200, 0) if shown == "REAL" else (0, 0, 255))
        cv2.rectangle(view, (x, y), (x + w, y + h), color, 3)
        cv2.putText(view, f"p_real {np.mean(hist):.2f}", (x, max(30, y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    cv2.putText(view, label, (30, 90), cv2.FONT_HERSHEY_SIMPLEX, 3, color, 6)
    s = 960 / view.shape[1]
    cv2.imshow("liveness", cv2.resize(view, None, fx=s, fy=s))
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
g.stop()
cv2.destroyAllWindows()