from __future__ import annotations

import argparse

import torch
import torch.nn as nn

from dataset import build_loaders
from model import build_model


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total = 0.0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(images)
    return total / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total, correct, seen = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        total += criterion(logits, labels).item() * len(images)
        correct += (logits.argmax(1) == labels).sum().item()
        seen += len(images)
    return total / seen, correct / seen


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images-dir", default="files")
    parser.add_argument("--labels", default="labels.txt")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--save", default="smile_cnn.pt")
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[device] {device}")

    train_loader, val_loader = build_loaders(args.images_dir, args.labels, args.batch_size, seed=args.seed)
    print(f"[data] train={len(train_loader.dataset)} val={len(val_loader.dataset)}")

    model = build_model(freeze_backbone=True, unfreeze_layer4=True).to(device)
    criterion = nn.CrossEntropyLoss()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable, lr=args.lr)

    history = {"train_loss": [], "val_loss": [], "val_acc": []}
    best_acc = 0.0

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        print(f"epoch {epoch:2d}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  val_acc={val_acc:.3f}")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({"state_dict": model.state_dict()}, args.save)

    print(f"[best] val_acc={best_acc:.3f}  saved -> {args.save}")

    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        epochs = range(1, args.epochs + 1)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
        ax1.plot(epochs, history["train_loss"], label="train")
        ax1.plot(epochs, history["val_loss"], label="validation")
        ax1.set_title("Loss"); ax1.set_xlabel("epoch"); ax1.legend()
        ax2.plot(epochs, history["val_acc"], color="green")
        ax2.set_title("Validation accuracy"); ax2.set_xlabel("epoch")
        fig.tight_layout(); fig.savefig("training_curve.png", dpi=120)
        print("[plot] saved training_curve.png")


if __name__ == "__main__":
    main()
