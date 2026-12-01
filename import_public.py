"""Import the Hugging Face 'printed_photos_attacks' sample into data/crops.

  python import_public.py --src C:/pubdata/pda/data --out data/crops --per_video 25

Layout expected in --src:  selfie/  livevid/  attack/   (files named 0.*, 1.*, ... 25.*; number = person)
Result:  data/crops/pubNN/real   <- live video frames + the selfie
         data/crops/pubNN/print  <- print-attack video frames
These are TRAINING-ONLY people (other camera, other people). Never use them for --val / --test.
"""
import argparse
import glob
import os

import cv2
import numpy as np

from common import crop_face, detect_face

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--out", default="data/crops")
ap.add_argument("--per_video", type=int, default=25, help="max crops saved per video")
ap.add_argument("--candidates", type=int, default=60, help="frames tried per video")
args = ap.parse_args()

VID = (".mp4", ".mov", ".avi", ".mkv")
IMG = (".jpg", ".jpeg", ".png")
JOBS = [("selfie", "real"), ("livevid", "real"), ("attack", "print")]


def save(frame, dst, name):
    box = detect_face(frame)
    if box is None:
        return False
    os.makedirs(dst, exist_ok=True)
    cv2.imwrite(os.path.join(dst, name), crop_face(frame, box), [cv2.IMWRITE_JPEG_QUALITY, 95])
    return True


def shrink(fr, max_side=1280):
    h, w = fr.shape[:2]
    s = max_side / max(h, w)
    return cv2.resize(fr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else fr


totals = {}
for folder, cls in JOBS:
    files = sorted(glob.glob(os.path.join(args.src, folder, "**", "*"), recursive=True))
    for f in files:
        ext = os.path.splitext(f)[1].lower()
        stem = os.path.splitext(os.path.basename(f))[0]
        if not stem.isdigit() or ext not in VID + IMG:
            continue
        person = f"pub{int(stem):02d}"
        dst = os.path.join(args.out, person, cls)
        n = 0
        if ext in IMG:
            im = cv2.imread(f)
            if im is not None and save(shrink(im), dst, f"{folder}_000.jpg"):
                n = 1
        else:
            cap = cv2.VideoCapture(f)
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if total <= 0:
                print("skip (no frames):", f)
                continue
            for k, idx in enumerate(np.linspace(0, total - 1, args.candidates).astype(int)):
                if n >= args.per_video:
                    break
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ok, fr = cap.read()
                if ok and fr is not None and save(shrink(fr), dst, f"{folder}_{k:03d}.jpg"):
                    n += 1
            cap.release()
        totals[(person, cls)] = totals.get((person, cls), 0) + n
        print(f"{folder}/{os.path.basename(f)} -> {person}/{cls}: {n}")

print("\nTOTAL real :", sum(v for (p, c), v in totals.items() if c == "real"))
print("TOTAL print:", sum(v for (p, c), v in totals.items() if c == "print"))