from __future__ import annotations

import os

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


def read_labels(labels_path: str) -> list[int]:
    labels = []
    with open(labels_path) as handle:
        for line in handle:
            parts = line.split()
            if parts:
                labels.append(int(parts[0]))
    return labels


class GenkiDataset(Dataset):
    def __init__(self, images_dir: str, labels_path: str, transform=None):
        self.images_dir = images_dir
        self.labels = read_labels(labels_path)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        filename = f"file{index + 1:04d}.jpg"
        image = Image.open(os.path.join(self.images_dir, filename)).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, self.labels[index]


class TransformSubset(Dataset):
    def __init__(self, subset, transform):
        self.subset = subset
        self.transform = transform

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, index):
        image, label = self.subset[index]
        return self.transform(image), label


def build_loaders(images_dir, labels_path, batch_size=32, val_ratio=0.2, seed=0):
    base = GenkiDataset(images_dir, labels_path, transform=None)
    val_size = int(len(base) * val_ratio)
    train_size = len(base) - val_size
    generator = torch.Generator().manual_seed(seed)
    train_subset, val_subset = random_split(base, [train_size, val_size], generator=generator)

    train_ds = TransformSubset(train_subset, train_transform)
    val_ds = TransformSubset(val_subset, eval_transform)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader
