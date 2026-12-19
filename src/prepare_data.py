import random
import shutil
from pathlib import Path

RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/splits")

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
# Remaining 0.15 goes to test
SEED = 42
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main():
    if not RAW_DIR.exists():
        raise FileNotFoundError(f"Raw dataset folder not found: {RAW_DIR.resolve()}")

    random.seed(SEED)

    # Clear previous splits if re-running so files don't duplicate
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)

    class_dirs = sorted([p for p in RAW_DIR.iterdir() if p.is_dir()])
    if not class_dirs:
        raise ValueError(f"No class subfolders found inside {RAW_DIR.resolve()}")

    for class_dir in class_dirs:
        images = [
            p for p in class_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        ]
        if not images:
            print(f"Skipping empty class folder: {class_dir.name}")
            continue

        random.shuffle(images)
        n = len(images)
        n_train = int(n * TRAIN_RATIO)
        n_val = int(n * VAL_RATIO)

        splits = {
            "train": images[:n_train],
            "val": images[n_train:n_train + n_val],
            "test": images[n_train + n_val:],
        }

        for split_name, files in splits.items():
            dest_dir = OUT_DIR / split_name / class_dir.name
            dest_dir.mkdir(parents=True, exist_ok=True)
            for src_file in files:
                shutil.copy2(src_file, dest_dir / src_file.name)

        print(
            f"{class_dir.name}: total={n} | "
            f"train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])}"
        )

    print(f"\nDone! Splits created inside: {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()