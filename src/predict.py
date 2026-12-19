import sys
from pathlib import Path
from PIL import Image
import torch
import torch.nn as nn
from torchvision import datasets, models, transforms

MODEL_PATH = Path("outputs/models/best_resnet18.pt")
TRAIN_DIR = Path("data/splits/train")
IMG_SIZE = 224


def main():
    if len(sys.argv) < 2:
        print("Usage: python src/predict.py <path-to-image>")
        sys.exit(1)

    img_path = Path(sys.argv[1])
    if not img_path.exists():
        raise FileNotFoundError(f"Image not found: {img_path.resolve()}")
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH.resolve()}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = datasets.ImageFolder(TRAIN_DIR).classes

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model = model.to(device)
    model.eval()

    tfm = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    img = Image.open(img_path).convert("RGB")
    tensor = tfm(img).unsqueeze(0).to(device)

    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1)[0]

    pred_idx = probs.argmax().item()
    print(f"Image: {img_path.name}")
    print(f"Predicted Class: {classes[pred_idx]} ({probs[pred_idx].item() * 100:.2f}% confidence)\n")
    print("All class probabilities:")
    for cls, p in zip(classes, probs.tolist()):
        print(f"  {cls}: {p * 100:.2f}%")


if __name__ == "__main__":
    main()