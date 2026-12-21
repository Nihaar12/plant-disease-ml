"""
prepare_data.py - STEP 2: split the images into train / validation / test.

Run:  python -m src.prepare_data

Takes data/raw/<class>/*.jpg and copies each class's images, shuffled with
a fixed seed, into data/splits/train (70%), val (15%) and test (15%).
  train -> the model learns from these
  val   -> used during training to pick the best epoch
  test  -> used only at the end, to report the final accuracy
"""
import random
import shutil

from src.config import DATA_RAW_DIR, DATA_SPLITS_DIR, SEED, TRAIN_RATIO, VAL_RATIO

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main():
    if not DATA_RAW_DIR.exists():
        raise FileNotFoundError(f"Raw dataset folder not found: {DATA_RAW_DIR.resolve()}")

    random.seed(SEED)

    # Clear previous splits if re-running so files don't duplicate
    if DATA_SPLITS_DIR.exists():
        shutil.rmtree(DATA_SPLITS_DIR)

    class_dirs = sorted([p for p in DATA_RAW_DIR.iterdir() if p.is_dir()])
    if not class_dirs:
        raise ValueError(f"No class subfolders found inside {DATA_RAW_DIR.resolve()}")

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
            dest_dir = DATA_SPLITS_DIR / split_name / class_dir.name
            dest_dir.mkdir(parents=True, exist_ok=True)
            for src_file in files:
                shutil.copy2(src_file, dest_dir / src_file.name)

        print(
            f"{class_dir.name}: total={n} | "
            f"train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])}"
        )

    print(f"\nDone! Splits created inside: {DATA_SPLITS_DIR.resolve()}")


if __name__ == "__main__":
    main()
