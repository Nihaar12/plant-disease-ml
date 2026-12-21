"""
build_dataset.py - STEP 1: build our 3-class dataset from PlantVillage.

Run:  python -m src.build_dataset path/to/PlantVillage-Dataset/raw/color

PlantVillage (https://github.com/spMohanty/PlantVillage-Dataset) has 38
folders such as "Tomato___Early_blight". We only need 3 classes, so we take
1,000 images per class from the tomato and potato folders below and copy them
into data/raw/<class>/. Equal numbers per class = a balanced dataset, so the
model is not biased towards one class.
"""
import random
import shutil
import sys
from pathlib import Path

from src.config import DATA_RAW_DIR, SEED

# our class  ->  {PlantVillage folder: how many images to take}
DATASET_PLAN = {
    "blight": {                       # 4 x 250 = 1,000
        "Potato___Early_blight": 250,
        "Potato___Late_blight": 250,
        "Tomato___Early_blight": 250,
        "Tomato___Late_blight": 250,
    },
    "healthy": {                      # 152 + 848 = 1,000 (PlantVillage has only 152 healthy potato leaves)
        "Potato___healthy": 152,
        "Tomato___healthy": 848,
    },
    "leaf_spot": {                    # 334 + 333 + 333 = 1,000
        "Tomato___Septoria_leaf_spot": 334,
        "Tomato___Bacterial_spot": 333,
        "Tomato___Target_Spot": 333,
    },
}


def main():
    if len(sys.argv) < 2:
        print("Usage: python -m src.build_dataset <PlantVillage raw/color folder>")
        sys.exit(1)
    plantvillage_dir = Path(sys.argv[1])
    random.seed(SEED)

    for our_class, folders in DATASET_PLAN.items():
        out_dir = DATA_RAW_DIR / our_class
        out_dir.mkdir(parents=True, exist_ok=True)
        for folder, count in folders.items():
            files = sorted((plantvillage_dir / folder).iterdir())
            random.shuffle(files)                          # pick a random sample
            for img in files[:count]:
                # keep the original folder name in the file name, e.g. Tomato___Early_blight__abc.jpg
                shutil.copy2(img, out_dir / f"{folder}__{img.name}")
        print(f"{our_class}: {len(list(out_dir.iterdir()))} images")


if __name__ == "__main__":
    main()
