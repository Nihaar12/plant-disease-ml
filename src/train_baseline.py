"""
train_baseline.py - STEP 4: a simple "classical" model to compare the CNN with.

Run:  python -m src.train_baseline

Instead of a neural network it uses:
  * features  = a colour histogram (how much red, green, blue is in the photo,
                16 bins per colour = 48 numbers per image)
  * classifier = a Random Forest (150 decision trees that vote)
If the CNN beats this, we know the CNN learns more than just colours.
The result is saved to outputs/metrics/baseline.json for the website.
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score

from src.config import (BASELINE_RESULTS_PATH, DATA_SPLITS_DIR, HIST_BINS_PER_CHANNEL, IMG_SIZE,
                        RF_TREES, SEED)


def extract_color_histogram(img_path: Path) -> np.ndarray:
    img = Image.open(img_path).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    arr = np.asarray(img, dtype=np.float32) / 255.0

    feats = []
    for ch in range(3):                       # red, green, blue
        hist, _ = np.histogram(arr[:, :, ch], bins=HIST_BINS_PER_CHANNEL, range=(0.0, 1.0))
        hist = hist.astype(np.float32)
        hist /= max(hist.sum(), 1.0)          # turn counts into fractions
        feats.append(hist)
    return np.concatenate(feats)


def load_split(split_dir: Path):
    """Histogram features (X) and class numbers (y) for every image in a split."""
    if not split_dir.exists():
        raise FileNotFoundError(f"Split folder not found: {split_dir.resolve()}")

    class_dirs = sorted([p for p in split_dir.iterdir() if p.is_dir()])
    classes = [p.name for p in class_dirs]
    X, y = [], []
    for label_idx, c_dir in enumerate(class_dirs):
        for img_path in sorted(c_dir.iterdir()):
            if img_path.is_file():
                X.append(extract_color_histogram(img_path))
                y.append(label_idx)
    return np.asarray(X), np.asarray(y), classes


def main():
    X_train, y_train, classes = load_split(DATA_SPLITS_DIR / "train")
    X_test, y_test, _ = load_split(DATA_SPLITS_DIR / "test")

    clf = RandomForestClassifier(n_estimators=RF_TREES, random_state=SEED)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Baseline (RGB Histogram + Random Forest) Test Acc: {accuracy:.4f}")
    print("\n=== Baseline Classification Report ===")
    print(classification_report(y_test, y_pred, target_names=classes, digits=4, zero_division=0))

    BASELINE_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    BASELINE_RESULTS_PATH.write_text(json.dumps({
        "name": "RGB Histogram + Random Forest",
        "accuracy": round(accuracy, 4),
        "macro_f1": round(f1_score(y_test, y_pred, average="macro"), 4),
        "notes": "Baseline",
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
