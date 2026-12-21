"""
app.py - the website (Flask web server).

This file only handles web requests. The real work is done by the modules in src/:
  quality_guard.py -> is this photo really a leaf?
  predictor.py     -> which disease? how sure? Grad-CAM heat map
  advice.py        -> what should the farmer do?

Pages / API:
  GET  /          the web page (templates/index.html)
  POST /predict   upload a leaf photo, get the diagnosis back as JSON
  GET  /metrics   model accuracy numbers for the "Model accuracy" panel
  GET  /health    quick check that the server and model are running

Run with:  python app.py   then open http://127.0.0.1:5000
"""
import io
import json

from flask import Flask, jsonify, render_template, request, send_from_directory
from PIL import Image

from src.advice import get_advice
from src.config import CONFIDENCE_THRESHOLD, METRICS_DIR
from src.predictor import PlantDiseasePredictor
from src.quality_guard import assess_leaf_image

app = Flask(__name__)

# Load the trained model ONCE when the server starts (not for every photo).
predictor = PlantDiseasePredictor()


@app.route("/")
def index():
    return render_template("index.html", crops=predictor.crops)


@app.route("/predict", methods=["POST"])
def predict():
    # 1. Read the uploaded photo and the farmer's choices
    if "file" not in request.files or request.files["file"].filename == "":
        return jsonify({"error": "No image uploaded."}), 400
    crop = request.form.get("crop", "general")
    lang = request.form.get("lang", "en")
    img = Image.open(io.BytesIO(request.files["file"].read())).convert("RGB")

    # 2. Quality check: reject photos that are not leaves (sky, skin, walls ...)
    quality = assess_leaf_image(img, strict_leaf_guard=True)
    if not quality["ok"]:
        reason = quality["warnings"][0] if quality["warnings"] else "Not a valid leaf image."
        return jsonify({
            "error": f"Invalid image: {reason}",
            "is_valid_leaf": False,
            "quality": quality,
        }), 422

    # 3. Ask the CNN for a diagnosis
    result = predictor.predict(img)
    predicted_class = result["predicted_class"]

    # 4. Look up the advice for that disease
    advice, advice_en, advice_hi = get_advice(predicted_class, crop, lang)

    # 5. Send everything back to the web page
    return jsonify({
        "predicted_class": predicted_class,
        "confidence": result["confidence"],
        "low_confidence": result["confidence"] < CONFIDENCE_THRESHOLD,
        "temperature": predictor.temperature,
        "quality": quality,
        "crop": crop,
        "lang": lang,
        "all_probabilities": result["all_probabilities"],
        "guidance": advice,
        "guidance_en": advice_en,
        "guidance_hi": advice_hi,
        "gradcam_b64": result["gradcam_by_class"].get(predicted_class),
        "gradcam_by_class": result["gradcam_by_class"],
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


@app.route("/health")
def health():
    return jsonify({
        "status": "ok",
        "device": str(predictor.device),
        "classes_count": len(predictor.classes),
        "crops": list(predictor.crops.keys()),
        "temperature": predictor.temperature,
    })


if __name__ == "__main__":
    app.run(debug=True)
