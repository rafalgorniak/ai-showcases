from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


def build_model(freeze_backbone: bool = True, unfreeze_layer4: bool = False) -> nn.Module:
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    if unfreeze_layer4:
        for param in model.layer4.parameters():
            param.requires_grad = True

    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_features, 2),
    )
    return model


def load_model(path: str, device: str = "cpu") -> nn.Module:
    model = build_model(freeze_backbone=False, unfreeze_layer4=True)
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model.to(device)
