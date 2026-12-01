import threading
import time

import cv2
import numpy as np

IMG = 224
MARGIN = 1.8                     # keep paper edges / screen bezels around the face
CLASSES = ["fake", "real"]       # index 0 = fake, 1 = real
FAKE_TYPES = ["print", "screen", "replay"]
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

# The phone stream arrives sideways when the phone is held in portrait.
# This value is for the FRONT camera with the phone in portrait.
# Always use the same camera and the same phone orientation for recording AND for the demo.
ROTATE = cv2.ROTATE_90_COUNTERCLOCKWISE

FD_ERROR = None
try:
    import mediapipe as mp
    _fd = mp.solutions.face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.5)
except Exception as e:
    _fd = None
    FD_ERROR = repr(e)
_haar = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def detect_face(bgr):
    """Return (x, y, w, h) of the largest face, or None."""
    h, w = bgr.shape[:2]
    if _fd is not None:
        res = _fd.process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        if not res.detections:
            return None
        d = max(res.detections, key=lambda d: d.location_data.relative_bounding_box.width)
        b = d.location_data.relative_bounding_box
        return int(b.xmin * w), int(b.ymin * h), int(b.width * w), int(b.height * h)
    faces = _haar.detectMultiScale(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), 1.1, 5, minSize=(60, 60))
    if len(faces) == 0:
        return None
    return tuple(int(v) for v in max(faces, key=lambda f: f[2] * f[3]))


def crop_face(bgr, box):
    """Square crop around the face with margin, resized to IMG x IMG."""
    x, y, bw, bh = box
    cx, cy = x + bw / 2, y + bh / 2
    s = max(8, int(max(bw, bh) * MARGIN))
    x0, y0 = int(cx - s / 2), int(cy - s / 2)
    h, w = bgr.shape[:2]
    pad = max(0, -x0, -y0, x0 + s - w, y0 + s - h)
    if pad:
        bgr = cv2.copyMakeBorder(bgr, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        x0 += pad
        y0 += pad
    crop = bgr[y0:y0 + s, x0:x0 + s]
    return cv2.resize(crop, (IMG, IMG), interpolation=cv2.INTER_AREA)


def to_tensor(crop_bgr):
    import torch
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = (rgb - np.array(MEAN, dtype=np.float32)) / np.array(STD, dtype=np.float32)
    return torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0)


class Grabber:
    """Reads the stream in a thread and always returns the newest frame (no lag buildup)."""

    def __init__(self, src):
        if isinstance(src, str) and src.isdigit():
            src = int(src)
        self.src = src
        self.cap = None
        self.frame = None
        self.running = True
        self._open()
        threading.Thread(target=self._run, daemon=True).start()

    def _open(self):
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
        self.cap = cv2.VideoCapture(self.src)

    def _run(self):
        fails = 0
        while self.running:
            try:
                ok, f = self.cap.read()
            except Exception:              # OpenCV can throw on a corrupt frame: reconnect
                time.sleep(0.2)
                self._open()
                fails = 0
                continue
            if ok and f is not None:
                self.frame = f
                fails = 0
            else:
                fails += 1
                time.sleep(0.05)
                if fails >= 20:            # ~1 s without frames: reconnect
                    self._open()
                    fails = 0

    def read(self):
        f = self.frame
        if f is None:
            return None
        return cv2.rotate(f, ROTATE) if ROTATE is not None else f

    def stop(self):
        self.running = False
        time.sleep(0.2)
        try:
            self.cap.release()
        except Exception:
            pass