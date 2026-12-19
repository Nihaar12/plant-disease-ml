import io
from pathlib import Path
from flask import Flask, jsonify, render_template, request
from PIL import Image
import torch
import torch.nn as nn
from torchvision import datasets, models, transforms

from src.gradcam import generate_gradcam_overlay

app = Flask(__name__)

MODEL_PATH = Path("outputs/models/best_resnet18.pt")
TRAIN_DIR = Path("data/splits/train")
IMG_SIZE = 224
CONFIDENCE_THRESHOLD = 60.0

TREATMENT_GUIDE = {
    "healthy": {
        "summary": "No visible disease symptoms detected on this leaf.",
        "actions": [
            "Maintain balanced watering and avoid wetting foliage late in the day.",
            "Keep airflow open between plants and monitor weekly for new spots.",
        ],
    },
    "blight": {
        "summary": "Potential blight pattern detected; isolate affected foliage early.",
        "actions": [
            "Prune and remove heavily infected leaves (do not compost diseased debris).",
            "Switch to drip or base watering and consult local extension/agronomy guidance for fungicide options.",
        ],
    },
    "leaf_spot": {
        "summary": "Potential leaf spot lesions detected; limit splash spread.",
        "actions": [
            "Remove spotted lower leaves and sanitize pruning tools between plants.",
            "Improve spacing for faster drying and verify crop-specific treatments with an agronomist.",
        ],
    },
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

classes = (
    sorted(datasets.ImageFolder(TRAIN_DIR).classes)
    if TRAIN_DIR.exists()
    else ["blight", "healthy", "leaf_spot"]
)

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
    img = Image.open(io.BytesIO(file.read())).convert("RGB")
    tensor = tfm(img).unsqueeze(0).to(device)

    tensor.requires_grad_(True)
    logits = model(tensor)
    probs = torch.softmax(logits, dim=1)[0].detach().cpu().tolist()

    pred_idx = int(torch.tensor(probs).argmax().item())
    predicted_class = classes[pred_idx]
    confidence = round(probs[pred_idx] * 100, 2)

    gradcam_b64 = generate_gradcam_overlay(
        model=model,
        target_layer=model.layer4[-1],
        tensor=tensor,
        pil_img=img,
        class_idx=pred_idx,
    )

    results = [
        {"class": cls, "probability": round(p * 100, 2)}
        for cls, p in sorted(zip(classes, probs), key=lambda x: x[1], reverse=True)
    ]

    guide = TREATMENT_GUIDE.get(
        predicted_class,
        {
            "summary": "Review leaf symptoms with a local agronomy reference.",
            "actions": [
                "Isolate suspect leaves and capture a closer, well-lit photo for verification."
            ],
        },
    )

    return jsonify({
        "predicted_class": predicted_class,
        "confidence": confidence,
        "low_confidence": confidence < CONFIDENCE_THRESHOLD,
        "all_probabilities": results,
        "guidance": guide,
        "gradcam_b64": gradcam_b64,
    })


if __name__ == "__main__":
    app.run(debug=True)