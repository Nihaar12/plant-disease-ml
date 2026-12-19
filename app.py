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
        "precautions": [
            "Inspect leaves weekly—especially lower foliage and undersides—for early spots or discoloration.",
            "Maintain proper plant spacing for sunlight penetration and airflow.",
            "Use clean, disinfected pruning tools and certified disease-free seeds or saplings.",
        ],
        "measures": [
            "Continue balanced watering at the soil level and avoid wetting leaves late in the evening.",
            "Apply balanced organic compost or recommended NPK fertilization based on soil health.",
            "Keep the field free of weeds that can harbor pests and fungal spores.",
        ],
    },
    "blight": {
        "summary": "Potential blight pattern detected; take prompt steps to protect nearby crops.",
        "precautions": [
            "Avoid overhead sprinkler irrigation; keep foliage as dry as possible.",
            "Do not work in the field when leaves are wet to prevent spreading spores on clothes or tools.",
            "Rotate crops next season (avoid planting the same host family in the same plot).",
        ],
        "measures": [
            "Prune and safely remove heavily infected leaves or plants (burn or bury—do not compost).",
            "Switch to drip or base watering and apply mulch to reduce soil splash onto lower leaves.",
            "Consult your local agricultural extension office or agronomist for approved copper-based or targeted fungicide sprays if spreading.",
        ],
    },
    "leaf_spot": {
        "summary": "Potential leaf spot lesions detected; limit splash and contact spread.",
        "precautions": [
            "Sanitize shears and hands with diluted disinfectant or alcohol between plants.",
            "Clear fallen infected debris from the soil surface immediately after harvest.",
            "Ensure good drainage so water does not pool around plant roots.",
        ],
        "measures": [
            "Remove spotted lower leaves to stop upward progression and improve ventilation.",
            "Avoid excessive nitrogen fertilizer, which produces soft foliage more prone to lesions.",
            "Consider neem oil (for mild early cases) or crop-specific fungicides recommended by a local agronomist.",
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
            "precautions": [
                "Isolate suspect plants from healthy rows until the issue is confirmed.",
                "Avoid wetting foliage and disinfect tools after touching affected leaves.",
            ],
            "measures": [
                "Capture a closer, well-lit photo of both the upper and lower leaf surfaces.",
                "Share the image with a local agricultural extension worker for accurate diagnosis.",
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