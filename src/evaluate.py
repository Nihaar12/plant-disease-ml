"""
evaluate.py - STEP 5: measure the trained CNN and save the results.

Run:  python -m src.evaluate      (after train_cnn and train_baseline)

What it does:
  1. Calibration: runs the VALIDATION images through the CNN and finds the
     temperature T that makes the % confidence most honest.
     Saved to outputs/calibration/temperature.json.
  2. Testing: predicts every TEST image (never used in training) and prints
     precision, recall and F1-score for each class.
  3. Saves for the website (outputs/metrics/):
       confusion_matrix_resnet18.png - which classes get mixed up
       comparison.json               - CNN vs Random Forest accuracy
"""
import json

import matplotlib
matplotlib.use("Agg")                     # draw pictures without opening a window
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from torch.utils.data import DataLoader
from torchvision import datasets

from src.calibration import fit_temperature
from src.config import BASELINE_RESULTS_PATH, DATA_SPLITS_DIR, METRICS_DIR, TEMPERATURE_PATH
from src.model import get_device, load_trained_model
from src.preprocessing import eval_transform

CM_FILE = "confusion_matrix_resnet18.png"


def get_logits(model, split: str, device):
    """CNN scores (logits) and true labels for every image of one split."""
    ds = datasets.ImageFolder(DATA_SPLITS_DIR / split, transform=eval_transform())
    all_logits, all_labels = [], []
    with torch.no_grad():
        for images, labels in DataLoader(ds, batch_size=64, shuffle=False):
            all_logits.append(model(images.to(device)).cpu())
            all_labels.append(labels)
    return torch.cat(all_logits), torch.cat(all_labels)


def main():
    device = get_device()
    classes = datasets.ImageFolder(DATA_SPLITS_DIR / "test").classes   # folder names = class names
    model = load_trained_model(len(classes), device)

    # 1. calibration on the validation set
    val_logits, val_labels = get_logits(model, "val", device)
    temperature = fit_temperature(val_logits, val_labels, TEMPERATURE_PATH)
    print(f"Temperature T = {temperature:.3f}  (saved to {TEMPERATURE_PATH})")

    # 2. test set results (temperature does not change which class wins)
    test_logits, test_labels = get_logits(model, "test", device)
    y_true, y_pred = test_labels.tolist(), test_logits.argmax(dim=1).tolist()
    accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    print("\n=== Classification Report (test set) ===")
    print(classification_report(y_true, y_pred, target_names=classes, digits=4, zero_division=0))

    # 3a. confusion matrix picture
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    disp = ConfusionMatrixDisplay(confusion_matrix(y_true, y_pred), display_labels=classes)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, cmap="Greens", colorbar=False)
    plt.title("Test Set Confusion Matrix")
    plt.tight_layout()
    plt.savefig(METRICS_DIR / CM_FILE, dpi=200)
    plt.close(fig)

    # 3b. comparison table shown on the website
    models = [{
        "name": "ResNet-18 (Calibrated)",
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "temperature": round(temperature, 3),
        "notes": "Primary inference model with Grad-CAM",
    }]
    if BASELINE_RESULTS_PATH.exists():       # written by train_baseline.py
        models.append(json.loads(BASELINE_RESULTS_PATH.read_text(encoding="utf-8")))
    comparison = {"models": models, "confusion_matrix_file": CM_FILE}
    (METRICS_DIR / "comparison.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    print(f"Test accuracy {accuracy:.4f} | macro F1 {macro_f1:.4f} | results saved to {METRICS_DIR}")


if __name__ == "__main__":
    main()
