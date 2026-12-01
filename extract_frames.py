"""Save N evenly spaced, sharpest-of-nearby frames from a video as JPG (source photos for print/screen fakes).

  python extract_frames.py source/p02/video.mp4 3
Writes  source/p02/video_frame1.jpg, _frame2.jpg, ...  (full resolution, upright)
"""
import os
import sys

import cv2
import numpy as np

path = sys.argv[1]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 3
cap = cv2.VideoCapture(path)
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
if total <= 0:
    sys.exit("could not read frames from " + path)
base = os.path.splitext(path)[0]


def sharpness(im):
    return cv2.Laplacian(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()


for i in range(n):
    centre = int(total * (i + 1) / (n + 1))
    best, best_s = None, -1.0
    for off in range(-6, 7, 2):              # pick the sharpest frame near the target
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, min(total - 1, centre + off)))
        ok, fr = cap.read()
        if ok and fr is not None:
            s = sharpness(fr)
            if s > best_s:
                best, best_s = fr, s
    out = f"{base}_frame{i + 1}.jpg"
    cv2.imwrite(out, best, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print("saved", out, best.shape[1], "x", best.shape[0])