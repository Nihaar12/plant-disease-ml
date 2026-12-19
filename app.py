import io
import json
from pathlib import Path
from flask import Flask, jsonify, render_template, request, send_from_directory
from PIL import Image
import torch
import torch.nn as nn
from torchvision import datasets, models, transforms

from src.calibration import load_temperature
from src.gradcam import generate_gradcam_overlay
from src.quality_guard import assess_leaf_image

app = Flask(__name__)

MODEL_PATH = Path("outputs/models/best_resnet18.pt")
TRAIN_DIR = Path("data/splits/train")
CLASSES_PATH = Path("classes.json")
TEMP_PATH = Path("outputs/calibration/temperature.json")
METRICS_DIR = Path("outputs/metrics")
IMG_SIZE = 224
CONFIDENCE_THRESHOLD = 60.0
TOP_K_GRADCAM = 2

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

CROP_OVERRIDES = {
    ("tomato", "blight"): {
        "summary": "Tomato blight pattern detected (early/late blight risk); act quickly to protect fruit trusses.",
        "precautions": [
            "Stake and prune lower suckers/leaves so foliage stays off wet soil.",
            "Avoid overhead watering—use drip irrigation or base watering early in the morning.",
            "Do not plant tomatoes or potatoes in the same bed next season.",
        ],
        "measures": [
            "Remove heavily spotted or dark-lesioned leaves immediately and bag/burn them off-site.",
            "Apply plastic or straw mulch around the base to block rain-splash spores.",
            "Consult a local KVK/extension agronomist for approved protectant fungicides if lesions spread.",
        ],
    },
    ("potato", "blight"): {
        "summary": "Potato blight pattern detected; protect haulms now to reduce tuber rot risk.",
        "precautions": [
            "Hill soil properly around stems so tubers stay covered and shielded from spores.",
            "Avoid working through dense canopies when leaves are wet from dew or rain.",
        ],
        "measures": [
            "Rogue out severely infected plants and destroy haulm debris away from storage.",
            "Check drainage channels in the ridge-and-furrow layout and verify approved sprays locally.",
        ],
    },
    ("sugarcane", "leaf_spot"): {
        "summary": "Sugarcane leaf spot/rust-like pattern detected; monitor ratoon vigor and trash.",
        "precautions": [
            "Use disease-free seed setts and sanitize cutting knives/implements between clumps.",
            "Maintain balanced trash management and avoid waterlogging in low-lying patches.",
        ],
        "measures": [
            "Remove heavily affected older leaves where feasible and keep bunds weed-free.",
            "Confirm variety-specific nutrition and foliar protection with a sugarcane research/extension officer.",
        ],
    },
}

HINDI_OVERRIDES = {
    "healthy": {
        "summary": "इस पत्ती पर रोग के स्पष्ट लक्षण नहीं दिखे हैं।",
        "precautions": [
            "हर सप्ताह निचली पत्तियों और उनके पीछे के हिस्से की जांच करें।",
            "हवा और धूप के लिए पौधों के बीच उचित दूरी रखें।",
            "साफ, कीटाणुरहित औजार और प्रमाणित बीज/पौध उपयोग करें।",
        ],
        "measures": [
            "जड़ के पास संतुलित सिंचाई करें; शाम को पत्तियों पर पानी न डालें।",
            "मिट्टी के अनुसार संतुलित खाद/कम्पोस्ट दें और खरपतवार हटाएं।",
        ],
    },
    "blight": {
        "summary": "झुलसा (blight) जैसे लक्षण संभावित हैं; पास की फसल बचाने के लिए तुरंत कदम उठाएं।",
        "precautions": [
            "फव्वारा (स्प्रिंकलर) सिंचाई से बचें और पत्तियों को सूखा रखें।",
            "पत्तियां गीली हों तब खेत में काम न करें; अगले मौसम में फसल चक्र अपनाएं।",
        ],
        "measures": [
            "अधिक संक्रमित पत्तियों या पौधों को हटाकर नष्ट करें (कम्पोस्ट न करें)।",
            "ड्रिप/आधार सिंचाई और मल्चिंग अपनाएं; स्थानीय कृषि केंद्र/विशेषज्ञ से दवा की पुष्टि करें।",
        ],
    },
    "leaf_spot": {
        "summary": "पत्ती धब्बा (leaf spot) जैसे लक्षण संभावित हैं; फैलाव रोकें।",
        "precautions": [
            "कटाई के औजारों को हर पौधे के बाद सैनिटाइज़ करें।",
            "गिरे हुए संक्रमित अवशेष हटाएं और जल-निकासी दुरुस्त रखें।",
        ],
        "measures": [
            "निचली दागदार पत्तियां हटाएं और अत्यधिक नाइट्रोजन से बचें।",
            "शुरुआती स्थिति में नीम तेल या विशेषज्ञ द्वारा अनुमोदित उपाय अपनाएं।",
        ],
    },
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if CLASSES_PATH.exists():
    _cfg = json.loads(CLASSES_PATH.read_text(encoding="utf-8"))
    classes = _cfg.get("classes", ["blight", "healthy", "leaf_spot"])
    CROPS = _cfg.get("crops", {"general": "General / Mixed Crop"})
else:
    classes = (
        sorted(datasets.ImageFolder(TRAIN_DIR).classes)
        if TRAIN_DIR.exists()
        else ["blight", "healthy", "leaf_spot"]
    )
    CROPS = {"general": "General / Mixed Crop"}

temperature = load_temperature(TEMP_PATH)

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


@app.route("/health")
def health():
    return jsonify({
        "status": "ok",
        "device": str(device),
        "classes_count": len(classes),
        "crops": list(CROPS.keys()),
        "temperature": temperature,
    })


@app.route("/metrics")
def metrics():
    comp_path = METRICS_DIR / "comparison.json"
    if not comp_path.exists():
        return jsonify({"models": [], "confusion_matrix_url": None})
    payload = json.loads(comp_path.read_text(encoding="utf-8"))
    cm_file = payload.get("confusion_matrix_file")
    cm_exists = bool(cm_file and (METRICS_DIR / cm_file).exists())
    payload["confusion_matrix_url"] = f"/metrics/assets/{cm_file}" if cm_exists else None
    return jsonify(payload)


@app.route("/metrics/assets/<path:filename>")
def metrics_asset(filename):
    return send_from_directory(METRICS_DIR, filename)


@app.route("/")
def index():
    return render_template("index.html", crops=CROPS)


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files or request.files["file"].filename == "":
        return jsonify({"error": "No image uploaded."}), 400

    crop = request.form.get("crop", "general")
    lang = request.form.get("lang", "en")
    file = request.files["file"]
    img = Image.open(io.BytesIO(file.read())).convert("RGB")

    quality = assess_leaf_image(img, strict_leaf_guard=True)
    if not quality["ok"]:
        reason = quality["warnings"][0] if quality["warnings"] else "Not a valid leaf image."
        return jsonify({
            "error": f"Invalid image: {reason}",
            "is_valid_leaf": False,
            "quality": quality,
        }), 422

    tensor = tfm(img).unsqueeze(0).to(device)
    tensor.requires_grad_(True)

    logits = model(tensor)
    scaled_logits = logits / temperature
    probs = torch.softmax(scaled_logits, dim=1)[0].detach().cpu().tolist()

    ranked = sorted(enumerate(probs), key=lambda x: x[1], reverse=True)
    pred_idx, top_prob = ranked[0]
    predicted_class = classes[pred_idx]
    confidence = round(top_prob * 100, 2)

    gradcam_by_class = {}
    for cls_idx, _ in ranked[: min(TOP_K_GRADCAM, len(classes))]:
        cls_name = classes[cls_idx]
        gradcam_by_class[cls_name] = generate_gradcam_overlay(
            model=model,
            target_layer=model.layer4[-1],
            tensor=tensor,
            pil_img=img,
            class_idx=cls_idx,
        )

    results = [
        {"class": classes[i], "probability": round(p * 100, 2)}
        for i, p in ranked
    ]

    base_guide = TREATMENT_GUIDE.get(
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
    override = CROP_OVERRIDES.get((crop, predicted_class))
    guide_en = {
        "summary": (override or base_guide)["summary"],
        "precautions": (override or base_guide)["precautions"],
        "measures": (override or base_guide)["measures"],
    }

    guide_hi = HINDI_OVERRIDES.get(predicted_class, guide_en)
    active_guide = guide_hi if lang == "hi" else guide_en

    return jsonify({
        "predicted_class": predicted_class,
        "confidence": confidence,
        "low_confidence": confidence < CONFIDENCE_THRESHOLD,
        "temperature": temperature,
        "quality": quality,
        "crop": crop,
        "lang": lang,
        "all_probabilities": results,
        "guidance": active_guide,
        "guidance_en": guide_en,
        "guidance_hi": guide_hi,
        "gradcam_b64": gradcam_by_class.get(predicted_class),
        "gradcam_by_class": gradcam_by_class,
    })


if __name__ == "__main__":
    app.run(debug=True)