"""The detection models, behind one small interface so that tests can replace them."""
import io

import cv2
import numpy as np
from PIL import Image

MAX_SIDE = 1920


def decode_jpeg(data):
    """Decode an untrusted JPEG, or return None. Dimensions are checked before decompressing it."""
    try:
        with Image.open(io.BytesIO(data), formats=['JPEG']) as img:
            if max(img.size) > MAX_SIDE or min(img.size) < 64:
                return None
        return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    except Exception:
        return None


def distinct(boxes):
    """
    Largest boxes first, without tiny ones and those mostly inside a larger one. If the face
    detector finds the same face twice, that must not look like several people.
    """
    def area(x, y, x1, y1):
        return max(x1 - x, 0) * max(y1 - y, 0)

    kept = []
    for b in sorted(boxes, key=lambda b: -area(*b)):
        if b[2] - b[0] >= 20 and b[3] - b[1] >= 20 and not any(
                area(max(b[0], k[0]), max(b[1], k[1]), min(b[2], k[2]), min(b[3], k[3])) > area(*b) / 2
                for k in kept):
            kept.append(b)
    return kept


class Vision:
    """Loads the models from models/, so the working directory must be the project folder."""

    def __init__(self):
        import live_proctor
        self.lp = live_proctor

    def faces(self, img):
        """Faces in the image as (box, landmarks), largest first"""
        h, w = img.shape[:2]
        boxes = [(max(int(x), 0), max(int(y), 0), min(int(x1), w), min(int(y1), h))
                 for x, y, x1, y1 in self.lp.find_faces(img, self.lp.face_model)]
        return [(box, self.lp.detect_marks(img, self.lp.landmark_model, list(box)))
                for box in distinct(boxes)]

    def measure(self, img, marks):
        return self.lp.measure(img, marks)

    def objects(self, img):
        """(number of people, whether a phone is visible)"""
        _, _, classes, nums = self.lp.yolo_predict(img)
        found = [int(c) for c in np.array(classes[0])[:int(nums[0])]]
        return found.count(self.lp.PERSON), self.lp.PHONE in found
