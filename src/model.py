"""
model.py - building and loading the ResNet-18 CNN.

ResNet-18 is a ready-made CNN design with 18 layers. Its last layer ("fc")
normally predicts 1000 ImageNet classes; we replace it with a layer that
predicts our 3 classes (blight, healthy, leaf_spot).
"""
import json

import torch
import torch.nn as nn
from torchvision import models

from src.config import CLASSES_PATH, DEFAULT_CLASSES, MODEL_PATH


def get_device() -> torch.device:
    """Use the GPU if there is one, otherwise the CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_resnet18(num_classes: int, pretrained: bool = False) -> nn.Module:
    """An empty (untrained) ResNet-18 with a new last layer for our classes."""
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def load_trained_model(num_classes: int, device: torch.device, path=MODEL_PATH) -> nn.Module:
    """ResNet-18 filled with the weights we saved after training, ready to predict."""
    if not path.exists():
        raise FileNotFoundError(f"Trained model not found: {path.resolve()}")
    model = build_resnet18(num_classes)
    model.load_state_dict(torch.load(path, map_location=device))
    model = model.to(device)
    model.eval()          # switch off training-only behaviour (dropout, batch-norm updates)
    return model


def load_class_config():
    """Class names and the crop list, read from classes.json."""
    if not CLASSES_PATH.exists():
        return list(DEFAULT_CLASSES), {"general": "General / Mixed Crop"}
    cfg = json.loads(CLASSES_PATH.read_text(encoding="utf-8"))
    classes = cfg.get("classes", list(DEFAULT_CLASSES))
    crops = cfg.get("crops", {"general": "General / Mixed Crop"})
    return classes, crops
