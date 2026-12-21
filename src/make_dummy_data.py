"""
make_dummy_data.py - OPTIONAL: make fake leaf pictures to test the pipeline.

Run:  python -m src.make_dummy_data

Draws simple green ellipses with brown/yellow spots into data/raw/ so you can
check that every step runs end-to-end without downloading the real dataset.
(The real project uses PlantVillage photos instead.)
"""
import random
from PIL import Image, ImageDraw

from src.config import DATA_RAW_DIR, SEED

OUT_DIR = DATA_RAW_DIR
IMAGES_PER_CLASS = 30
IMG_SIZE = 224          # size of the fake pictures (they are resized later anyway)

CLASSES = {
    "healthy":   {"leaf": (45, 145, 55),  "spot": (75, 175, 80),  "spots": 0},
    "blight":    {"leaf": (70, 120, 45),  "spot": (125, 85, 35),  "spots": 8},
    "leaf_spot": {"leaf": (50, 130, 50),  "spot": (165, 125, 35), "spots": 12},
}

def make_leaf(leaf_color, spot_color, num_spots):
    img = Image.new("RGB", (IMG_SIZE, IMG_SIZE), (235, 240, 235))
    draw = ImageDraw.Draw(img)
    draw.ellipse([25, 25, 199, 199], fill=leaf_color)
    for _ in range(num_spots):
        x = random.randint(55, 155)
        y = random.randint(55, 155)
        r = random.randint(5, 14)
        draw.ellipse([x - r, y - r, x + r, y + r], fill=spot_color)
    return img

def main():
    random.seed(SEED)
    for class_name, cfg in CLASSES.items():
        class_dir = OUT_DIR / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        for i in range(IMAGES_PER_CLASS):
            img = make_leaf(cfg["leaf"], cfg["spot"], cfg["spots"])
            img.save(class_dir / f"{class_name}_{i:02d}.png")
        print(f"Created {IMAGES_PER_CLASS} images in {class_dir}")

if __name__ == "__main__":
    main()
