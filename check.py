"""Diagnose why no face is found.   python check.py http://<ip>:8080/videofeed"""
import sys
import time

import cv2

from common import FD_ERROR, Grabber, _fd, detect_face

g = Grabber(sys.argv[1])
t0 = time.time()
while g.read() is None and time.time() - t0 < 10:
    time.sleep(0.1)
if g.read() is None:
    print("NO FRAME received from the phone")
    sys.exit()
time.sleep(1)
f = g.read()
print("frame size (w x h):", f.shape[1], "x", f.shape[0])
print("detector:", "mediapipe" if _fd is not None else "OpenCV Haar (mediapipe not working)")
if FD_ERROR:
    print("mediapipe error:", FD_ERROR)
cv2.imwrite("check_frame.jpg", f)
print("saved check_frame.jpg  (open it and look: is your face visible and upright?)")
rots = {"0 (as is)": None, "90 clockwise": cv2.ROTATE_90_CLOCKWISE, "180": cv2.ROTATE_180,
        "90 counter-clockwise": cv2.ROTATE_90_COUNTERCLOCKWISE}
for name, code in rots.items():
    im = f if code is None else cv2.rotate(f, code)
    print(f"rotation {name}: face {'FOUND' if detect_face(im) is not None else 'not found'}")
g.stop()