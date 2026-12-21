"""
evaluate.py - STEP 5: measure how good the trained CNN is.

Run:  python -m src.evaluate

Predicts every image in the TEST set (never used for training) and prints
precision, recall and F1-score for each class. Also saves a confusion matrix
picture to outputs/reports/confusion_matrix.png.
"""
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from torch.utils.data import DataLoader
from torchvision import datasets

from src.config import BATCH_SIZE, DATA_SPLITS_DIR, REPORTS_DIR
from src.model import get_device, load_trained_model
from src.preprocessing import eval_transform

TEST_DIR = DATA_SPLITS_DIR / "test"


def main():
    if not TEST_DIR.exists():
        raise FileNotFoundError(f"Test split not found: {TEST_DIR.resolve()}")

    device = get_device()
    test_ds = datasets.ImageFolder(TEST_DIR, transform=eval_transform())
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)
    classes = test_ds.classes
    model = load_trained_model(len(classes), device)

    # Predict every test image and remember the true and predicted labels
    y_true, y_pred = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images.to(device))
            y_pred.extend(outputs.argmax(dim=1).cpu().tolist())
            y_true.extend(labels.tolist())

    print("=== Classification Report ===")
    print(classification_report(y_true, y_pred, target_names=classes, digits=4, zero_division=0))

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    disp = ConfusionMatrixDisplay(confusion_matrix=confusion_matrix(y_true, y_pred),
                                  display_labels=classes)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, cmap="Greens", colorbar=False)
    plt.title("Test Set Confusion Matrix")
    plt.tight_layout()
    cm_path = REPORTS_DIR / "confusion_matrix.png"
    plt.savefig(cm_path, dpi=200)
    plt.close(fig)
    print(f"Saved confusion matrix to: {cm_path.resolve()}")


if __name__ == "__main__":
    main()
