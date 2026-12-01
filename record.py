"""Record labelled face crops straight from the phone stream (same pipeline as the demo).

Example:
  python record.py --url http://192.168.1.50:8080/video --person ali --cls real --seconds 40
  python record.py --url ... --person ali --cls print  --seconds 40
  python record.py --url ... --person ali --cls screen --seconds 40
  python record.py --url ... --person ali --cls replay --seconds 40

--person is the identity of the FACE shown (also for fakes), so fakes of ali stay in ali's split.
Move the phone / the fake around while recording: distance, angle, lighting, brightness.
"""
import argparse
import os
import time

import cv2

from common import Grabber, crop_face, detect_face

ap = argparse.ArgumentParser()
ap.add_argument("--url", required=True)
ap.add_argument("--person", required=True)
ap.add_argument("--cls", required=True, choices=["real", "print", "screen", "replay"])
ap.add_argument("--seconds", type=float, default=40)
ap.add_argument("--gap", type=float, default=0.2, help="seconds between saved frames")
ap.add_argument("--out", default="data/crops")
ap.add_argument("--nowindow", action="store_true",
                help="no preview window (use when the fake is shown on this laptop's screen)")
ap.add_argument("--delay", type=float, default=3, help="seconds before recording starts")
args = ap.parse_args()

out = os.path.join(args.out, args.person, args.cls)
os.makedirs(out, exist_ok=True)
g = Grabber(args.url)
while g.read() is None:
    time.sleep(0.1)

print(f"Starting in {args.delay:g} s ...")
t0 = time.time()
while time.time() - t0 < args.delay:
    f = g.read()
    if not args.nowindow:
        cv2.imshow("record", f)
        cv2.waitKey(1)
    else:
        time.sleep(0.05)

n, last, start = 0, 0.0, time.time()
tag = int(start)
while time.time() - start < args.seconds:
    f = g.read()
    box = detect_face(f)
    view = f.copy()
    if box:
        x, y, w, h = box
        cv2.rectangle(view, (x, y), (x + w, y + h), (0, 255, 0), 2)
        if time.time() - last >= args.gap:
            cv2.imwrite(os.path.join(out, f"{tag}_{n:04d}.jpg"), crop_face(f, box), [cv2.IMWRITE_JPEG_QUALITY, 95])
            n += 1
            last = time.time()
    if args.nowindow:
        time.sleep(0.02)
        continue
    cv2.putText(view, f"{args.person}/{args.cls}  saved {n}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
    cv2.imshow("record", view)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
g.stop()
cv2.destroyAllWindows()
print(f"Saved {n} crops to {out}")