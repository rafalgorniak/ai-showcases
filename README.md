# Smile detector — CNN + transfer learning + live webcam

Second demo for the "AI transformation" talk. Pipeline:

```
camera frame -> face detector (YuNet) -> crop face
             -> ResNet18 (fine-tuned) -> smile probability
             -> green box (smile) / red box (no smile)
```

Clean separation of concerns:
- **Face detection** is a solved problem -> we use OpenCV's YuNet DNN detector
  (`face_detection_yunet_2023mar.onnx`). OpenCV 5 removed the old Haar
  `CascadeClassifier`, so YuNet is the modern replacement.
- **Smile classification** is our contribution -> a ResNet18 pretrained on
  ImageNet, fine-tuned on GENKI-4K (transfer learning).

## Files

- `model.py`   — ResNet18 with a 2-class head; option to unfreeze `layer4`.
- `dataset.py` — GENKI-4K loading, ImageNet normalization, augmentation, split.
- `train.py`   — fine-tuning loop, saves best weights (`smile_cnn.pt`) + curve.
- `facedet.py` — YuNet DNN face detector wrapper.
- `webcam.py`  — live demo: detect face, classify, draw green/red box.
- `files/`, `labels.txt` — GENKI-4K images and smile labels.

## Data

GENKI-4K: 4000 face images, `labels.txt` first column = smile (1) / no smile (0),
row N corresponds to `files/fileNNNN.jpg`.

## Train

```
pip install -r requirements.txt
python train.py --epochs 8 --plot
```

Transfer learning: the ImageNet backbone is frozen except `layer4`, which is
fine-tuned together with the new classification head. Reaches ~0.89 validation
accuracy in 8 epochs on CPU.

## Live demo

```
python webcam.py --weights smile_cnn.pt
```
or just
```
python webcam.py
```

Green box = smiling, red box = not smiling, with the probability shown.
Press `q` to quit. Use `--threshold` to tune sensitivity, `--camera` to pick
another camera index.
