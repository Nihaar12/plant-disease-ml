"""
predict.py - diagnose ONE photo from the command line (no website needed).

Run:  python -m src.predict path/to/leaf.jpg

Uses the same PlantDiseasePredictor as the website, so the answer here is
the same as the answer on the web page.
"""
import sys
from pathlib import Path

from PIL import Image

from src.predictor import PlantDiseasePredictor


def main():
    if len(sys.argv) < 2:
        print("Usage: python -m src.predict <path-to-image>")
        sys.exit(1)

    img_path = Path(sys.argv[1])
    if not img_path.exists():
        raise FileNotFoundError(f"Image not found: {img_path.resolve()}")

    predictor = PlantDiseasePredictor()
    img = Image.open(img_path).convert("RGB")
    result = predictor.predict(img, with_gradcam=False)

    print(f"Image: {img_path.name}")
    print(f"Predicted Class: {result['predicted_class']} ({result['confidence']:.2f}% confidence)\n")
    print("All class probabilities:")
    for row in result["all_probabilities"]:
        print(f"  {row['class']}: {row['probability']:.2f}%")


if __name__ == "__main__":
    main()
