from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

DATA_DIR = Path("data/splits/test")
MODEL_PATH = Path("outputs/models/best_resnet18.pt")
OUT_DIR = Path("outputs/reports")
IMG_SIZE = 224
BATCH_SIZE = 32


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Saved model not found: {MODEL_PATH.resolve()}")
    if not DATA_DIR.exists():
        raise FileNotFoundError(f"Test split not found: {DATA_DIR.resolve()}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    eval_tfms = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    test_ds = datasets.ImageFolder(DATA_DIR, transform=eval_tfms)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)
    classes = test_ds.classes

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model = model.to(device)
    model.eval()

    y_true, y_pred = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=1).cpu().tolist()
            y_pred.extend(preds)
            y_true.extend(labels.tolist())

    print("=== Classification Report ===")
    print(classification_report(y_true, y_pred, target_names=classes, digits=4, zero_division=0))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, cmap="Greens", colorbar=False)
    plt.title("Test Set Confusion Matrix")
    plt.tight_layout()
    cm_path = OUT_DIR / "confusion_matrix.png"
    plt.savefig(cm_path, dpi=200)
    plt.close(fig)
    print(f"Saved confusion matrix to: {cm_path.resolve()}")


if __name__ == "__main__":
    main()