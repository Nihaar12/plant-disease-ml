import io
from pathlib import Path
from flask import Flask, render_template, request, jsonify
from PIL import Image
import torch
import torch.nn as nn
from torchvision import datasets, models, transforms

app = Flask(__name__)

MODEL_PATH = Path("outputs/models/best_resnet18.pt")
TRAIN_DIR = Path("data/splits/train")
IMG_SIZE = 224

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load class names from your training split folders
classes = sorted(datasets.ImageFolder(TRAIN_DIR).classes) if TRAIN_DIR.exists() else ["blight", "healthy", "leaf_spot"]

# Build and load ResNet-18 model once at startup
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


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files or request.files["file"].filename == "":
        return jsonify({"error": "No image uploaded."}), 400

    file = request.files["file"]
    img_bytes = file.read()
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    tensor = tfm(img).unsqueeze(0).to(device)

    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1)[0].cpu().tolist()

    pred_idx = int(torch.tensor(probs).argmax().item())
    results = [
        {"class": cls, "probability": round(p * 100, 2)}
        for cls, p in sorted(zip(classes, probs), key=lambda x: x[1], reverse=True)
    ]

    return jsonify({
        "predicted_class": classes[pred_idx],
        "confidence": round(probs[pred_idx] * 100, 2),
        "all_probabilities": results,
    })


if __name__ == "__main__":
    app.run(debug=True)