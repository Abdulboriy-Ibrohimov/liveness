"""Turn shared photos/videos from classmates into face crops.

Expected raw layout:  data/raw/<person>/<real|print|screen|replay>/<files: jpg/png/mp4/mov>
Output:               data/crops/<person>/<cls>/*.jpg
  python prepare.py --raw data/raw --out data/crops --every 5
"""
import argparse
import glob
import os

import cv2

from common import CLASSES, FAKE_TYPES, crop_face, detect_face

ap = argparse.ArgumentParser()
ap.add_argument("--raw", default="data/raw")
ap.add_argument("--out", default="data/crops")
ap.add_argument("--every", type=int, default=5, help="use every Nth video frame")
args = ap.parse_args()

IMG_EXT = (".jpg", ".jpeg", ".png", ".webp")
VID_EXT = (".mp4", ".mov", ".avi", ".mkv", ".webm")
total = 0
for person in sorted(os.listdir(args.raw)):
    for cls in ["real"] + FAKE_TYPES:
        src = os.path.join(args.raw, person, cls)
        if not os.path.isdir(src):
            continue
        dst = os.path.join(args.out, person, cls)
        os.makedirs(dst, exist_ok=True)
        n = 0
        for f in sorted(glob.glob(os.path.join(src, "*"))):
            ext = os.path.splitext(f)[1].lower()
            frames = []
            if ext in IMG_EXT:
                im = cv2.imread(f)
                frames = [im] if im is not None else []
            elif ext in VID_EXT:
                cap = cv2.VideoCapture(f)
                i = 0
                while True:
                    ok, fr = cap.read()
                    if not ok:
                        break
                    if i % args.every == 0:
                        frames.append(fr)
                    i += 1
                cap.release()
            base = os.path.splitext(os.path.basename(f))[0]
            for k, fr in enumerate(frames):
                box = detect_face(fr)
                if box is None:
                    continue
                cv2.imwrite(os.path.join(dst, f"{base}_{k:04d}.jpg"), crop_face(fr, box), [cv2.IMWRITE_JPEG_QUALITY, 95])
                n += 1
        print(f"{person}/{cls}: {n}")
        total += n
print("total crops:", total)