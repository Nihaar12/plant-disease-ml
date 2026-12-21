"""
predictor.py - turns ONE leaf photo into a diagnosis.

Steps inside predict():
  1. prepare the photo (resize + normalise)            -> preprocessing.py
  2. run it through the trained ResNet-18              -> model.py
  3. divide the scores by the temperature, then softmax -> calibration.py
     (this makes the % confidence more honest)
  4. sort the classes from most to least likely
  5. draw Grad-CAM heat maps for the top classes       -> gradcam.py
     (shows WHICH part of the leaf the model looked at)

Both the website (app.py) and the command-line tool (predict.py) use this
same class, so they always give the same answer.
"""
import torch
from PIL import Image

from src.calibration import load_temperature
from src.config import TEMPERATURE_PATH, TOP_K_GRADCAM
from src.gradcam import generate_gradcam_overlay
from src.model import get_device, load_class_config, load_trained_model
from src.preprocessing import eval_transform


class PlantDiseasePredictor:
    def __init__(self):
        self.device = get_device()
        self.classes, self.crops = load_class_config()
        self.temperature = load_temperature(TEMPERATURE_PATH)
        self.model = load_trained_model(len(self.classes), self.device)
        self.transform = eval_transform()

    def predict(self, img: Image.Image, with_gradcam: bool = True) -> dict:
        # 1. photo -> tensor of shape [1, 3, 128, 128]
        tensor = self.transform(img).unsqueeze(0).to(self.device)
        tensor.requires_grad_(True)          # Grad-CAM needs gradients

        # 2 + 3. model scores ("logits") -> calibrated probabilities
        logits = self.model(tensor)
        probs = torch.softmax(logits / self.temperature, dim=1)[0].detach().cpu().tolist()

        # 4. rank classes, best first
        ranked = sorted(enumerate(probs), key=lambda x: x[1], reverse=True)
        best_idx, best_prob = ranked[0]

        # 5. heat maps for the top-K classes
        gradcam_by_class = {}
        if with_gradcam:
            for cls_idx, _ in ranked[: min(TOP_K_GRADCAM, len(self.classes))]:
                gradcam_by_class[self.classes[cls_idx]] = generate_gradcam_overlay(
                    model=self.model,
                    target_layer=self.model.layer4[-1],   # last convolution block
                    tensor=tensor,
                    pil_img=img,
                    class_idx=cls_idx,
                )

        return {
            "predicted_class": self.classes[best_idx],
            "confidence": round(best_prob * 100, 2),
            "all_probabilities": [
                {"class": self.classes[i], "probability": round(p * 100, 2)} for i, p in ranked
            ],
            "gradcam_by_class": gradcam_by_class,
        }
