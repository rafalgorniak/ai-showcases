from __future__ import annotations

import argparse

import cv2
import torch
from PIL import Image

from dataset import eval_transform
from facedet import FaceDetector
from model import load_model

GREEN = (0, 200, 0)
RED = (0, 0, 255)


def predict_smile(model, face_bgr, device):
    face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    tensor = eval_transform(Image.fromarray(face_rgb)).unsqueeze(0).to(device)
    with torch.no_grad():
        prob = torch.softmax(model(tensor), dim=1)[0, 1].item()
    return prob


def draw_face(frame, box, prob, threshold):
    x, y, w, h = box
    smiling = prob >= threshold
    color = GREEN if smiling else RED
    label = f"SMILE {prob:.2f}" if smiling else f"NO SMILE {prob:.2f}"
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 3)
    cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="smile_cnn.pt")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=0.5)
    return parser.parse_args()


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[1/4] Device: {device}", flush=True)

    print("[2/4] Loading model (may download ImageNet weights on first run)...", flush=True)
    model = load_model(args.weights, device)
    print("[2/4] Model loaded.", flush=True)

    print("[3/4] Loading face detector...", flush=True)
    detector = FaceDetector()
    print("[3/4] Face detector loaded.", flush=True)

    print("[4/4] Opening camera...", flush=True)
    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError("Cannot open camera")
    print("[4/4] Camera opened.", flush=True)

    print("Press 'ctr+C' to quit.", flush=True)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        for (x, y, w, h) in detector.detect(frame):
            face = frame[y:y + h, x:x + w]
            if face.size == 0:
                continue
            prob = predict_smile(model, face, device)
            draw_face(frame, (x, y, w, h), prob, args.threshold)

        cv2.imshow("Smile detector (green=smile, red=no smile)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
