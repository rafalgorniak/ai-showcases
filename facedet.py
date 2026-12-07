from __future__ import annotations

import os

import cv2

MODEL_FILE = os.path.join(os.path.dirname(__file__), "face_detection_yunet_2023mar.onnx")


class FaceDetector:
    def __init__(self, model_path: str = MODEL_FILE, score_threshold: float = 0.7):
        if not os.path.exists(model_path):
            raise RuntimeError(f"Face model not found: {model_path}")
        self.detector = cv2.FaceDetectorYN_create(model_path, "", (320, 320), score_threshold)

    def detect(self, frame_bgr):
        h, w = frame_bgr.shape[:2]
        self.detector.setInputSize((w, h))
        _, faces = self.detector.detect(frame_bgr)
        boxes = []
        if faces is not None:
            for face in faces:
                x, y, bw, bh = face[:4].astype(int)
                x, y = max(x, 0), max(y, 0)
                boxes.append((x, y, bw, bh))
        return boxes
