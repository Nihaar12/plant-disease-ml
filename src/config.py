"""
config.py - ALL project settings in one place.

Every other file imports its settings from here, so if you want to change
something (image size, number of epochs, file paths ...) you change it once,
here, and the whole project follows.
"""
from pathlib import Path

# ---------------------------------------------------------------- folders
DATA_RAW_DIR = Path("data/raw")          # original images, one folder per class
DATA_SPLITS_DIR = Path("data/splits")    # train / val / test folders made by prepare_data.py

MODELS_DIR = Path("outputs/models")
MODEL_PATH = MODELS_DIR / "best_resnet18.pt"       # trained CNN weights
HISTORY_PATH = MODELS_DIR / "history.json"         # accuracy/loss of every epoch
TEMPERATURE_PATH = Path("outputs/calibration/temperature.json")
METRICS_DIR = Path("outputs/metrics")              # numbers + pictures shown on the website
REPORTS_DIR = Path("outputs/reports")              # output of evaluate.py
CLASSES_PATH = Path("classes.json")                # class names + crop list

# ---------------------------------------------------------------- classes
# Order matters: it must match the alphabetical folder order used in training.
DEFAULT_CLASSES = ["blight", "healthy", "leaf_spot"]

# ---------------------------------------------------------------- images
IMG_SIZE = 128                 # every image is resized to 128 x 128 pixels
# Mean and standard deviation of the ImageNet dataset, used to normalise colours.
NORMALIZE_MEAN = [0.485, 0.456, 0.406]
NORMALIZE_STD = [0.229, 0.224, 0.225]

# ---------------------------------------------------------------- data split
TRAIN_RATIO = 0.70             # 70% train, 15% validation, 15% test
VAL_RATIO = 0.15
SEED = 42                      # fixed random seed so results can be repeated

# ---------------------------------------------------------------- CNN training
BATCH_SIZE = 32
EPOCHS = 18
MAX_LR = 2e-3                  # highest learning rate of the OneCycle schedule
WEIGHT_DECAY = 1e-4
PRETRAINED = False             # True = start from ImageNet weights (needs internet)

# ---------------------------------------------------------------- baseline model
HIST_BINS_PER_CHANNEL = 16     # colour histogram size for the Random Forest
RF_TREES = 150

# ---------------------------------------------------------------- web app
CONFIDENCE_THRESHOLD = 60.0    # below this %, the app warns "low confidence"
TOP_K_GRADCAM = 2              # Grad-CAM heat maps are made for the top 2 classes
