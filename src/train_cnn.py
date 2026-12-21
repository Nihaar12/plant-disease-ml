"""
train_cnn.py - STEP 3: train the ResNet-18 CNN.

Run:  python -m src.train_cnn

What it does:
  * loads the train / val / test images (train images get random flips etc.)
  * trains for EPOCHS rounds with the AdamW optimiser and a OneCycle
    learning-rate schedule (LR rises to MAX_LR, then slowly falls)
  * after every epoch checks accuracy on the validation set and keeps the
    best model in outputs/models/best_resnet18.pt
  * saves accuracy/loss of every epoch to outputs/models/history.json
  * finally reports accuracy on the test set (images never seen in training)
"""
import json
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets

from src.config import (BATCH_SIZE, DATA_SPLITS_DIR, EPOCHS, HISTORY_PATH, MAX_LR,
                        MODEL_PATH, MODELS_DIR, PRETRAINED, SEED, WEIGHT_DECAY)
from src.model import build_resnet18, get_device
from src.preprocessing import eval_transform, train_transform


def get_dataloaders():
    """DataLoaders feed the images to the model in small batches."""
    train_ds = datasets.ImageFolder(DATA_SPLITS_DIR / "train", transform=train_transform())
    val_ds = datasets.ImageFolder(DATA_SPLITS_DIR / "val", transform=eval_transform())
    test_ds = datasets.ImageFolder(DATA_SPLITS_DIR / "test", transform=eval_transform())
    return (
        DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2),
        DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=2),
        DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=2),
        train_ds.classes,
    )


def run_epoch(model, loader, criterion, device, optimizer=None, scheduler=None):
    """
    One pass over all images in `loader`.
    With an optimizer it TRAINS (updates the weights);
    without one it only MEASURES loss and accuracy.
    """
    training = optimizer is not None
    model.train(training)
    total_loss, correct, total = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            if training:
                optimizer.zero_grad()
                loss.backward()        # work out how each weight should change
                optimizer.step()       # change the weights
                scheduler.step()       # move the learning rate along the OneCycle curve
            total_loss += loss.item() * labels.size(0)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)
    return total_loss / max(total, 1), correct / max(total, 1)


def main():
    torch.manual_seed(SEED)
    device = get_device()
    train_loader, val_loader, test_loader, classes = get_dataloaders()

    model = build_resnet18(len(classes), pretrained=PRETRAINED).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=MAX_LR / 2, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=MAX_LR, epochs=EPOCHS, steps_per_epoch=len(train_loader))

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    history, best_val_acc = [], 0.0

    for epoch in range(1, EPOCHS + 1):
        start = time.time()
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, device, optimizer, scheduler)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device)
        history.append(dict(epoch=epoch, train_loss=tr_loss, train_acc=tr_acc,
                            val_loss=val_loss, val_acc=val_acc))
        print(f"Epoch {epoch:02d}/{EPOCHS} | Train Acc: {tr_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | {time.time() - start:.0f}s")
        if val_acc >= best_val_acc:          # keep only the best model
            best_val_acc = val_acc
            torch.save(model.state_dict(), MODEL_PATH)

    with open(HISTORY_PATH, "w") as f:
        json.dump(dict(classes=classes, history=history), f, indent=1)

    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    test_loss, test_acc = run_epoch(model, test_loader, criterion, device)
    print(f"Best Val Acc: {best_val_acc:.4f} | Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.4f}")


if __name__ == "__main__":
    main()
