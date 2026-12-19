from pathlib import Path
import numpy as np
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

DATA_DIR = Path("data/splits")
IMG_SIZE = 128
BINS_PER_CHANNEL = 16
SEED = 42


def extract_color_histogram(img_path: Path) -> np.ndarray:
    img = Image.open(img_path).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    arr = np.asarray(img, dtype=np.float32) / 255.0

    feats = []
    for ch in range(3):
        hist, _ = np.histogram(arr[:, :, ch], bins=BINS_PER_CHANNEL, range=(0.0, 1.0))
        hist = hist.astype(np.float32)
        hist /= max(hist.sum(), 1.0)
        feats.append(hist)
    return np.concatenate(feats)


def load_split(split_dir: Path):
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
    X_train, y_train, classes = load_split(DATA_DIR / "train")
    X_test, y_test, _ = load_split(DATA_DIR / "test")

    clf = RandomForestClassifier(n_estimators=150, random_state=SEED)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"Baseline (RGB Histogram + Random Forest) Test Acc: {acc:.4f}")
    print("\n=== Baseline Classification Report ===")
    print(classification_report(y_test, y_pred, target_names=classes, digits=4, zero_division=0))


if __name__ == "__main__":
    main()