# Plant Disease Detection Using Machine Learning

A ResNet-18 CNN (PyTorch) that sorts a leaf photo into **blight**, **healthy** or **leaf_spot**, with a Random Forest baseline for comparison and a Flask website for farmers.

Test accuracy: **ResNet-18 97.33%** vs Random Forest baseline 90.22% (450 PlantVillage test images).

## How the code is organised

The code has two parts: **building blocks** (small modules that each do one job) and **steps** (scripts you run in order). The steps and the website reuse the same building blocks, so nothing is written twice.

```
plant-disease-ml/
├── app.py                  WEBSITE: Flask routes only (/, /predict, /metrics, /health)
├── templates/index.html    the web page
├── classes.json            class names + crop list
│
├── src/
│   │  ── building blocks ──────────────────────────────────────────
│   ├── config.py           ALL settings and file paths in one place
│   ├── preprocessing.py    resize + normalise images (and augmentation for training)
│   ├── model.py            build / load the ResNet-18
│   ├── quality_guard.py    "is this photo really a leaf?" (colour rules)
│   ├── calibration.py      temperature scaling -> honest % confidence
│   ├── gradcam.py          heat map: where did the model look?
│   ├── predictor.py        photo -> disease + confidence + heat map (uses the 4 above)
│   ├── advice.py           what the farmer should do (English / Hindi)
│   │
│   │  ── steps (run in this order) ───────────────────────────────
│   ├── build_dataset.py    STEP 1: pick 1,000 PlantVillage images per class
│   ├── prepare_data.py     STEP 2: split into train 70% / val 15% / test 15%
│   ├── train_cnn.py        STEP 3: train ResNet-18
│   ├── train_baseline.py   STEP 4: train the Random Forest baseline
│   ├── evaluate.py         STEP 5: temperature, test accuracy / F1, confusion matrix
│   └── predict.py          diagnose one photo from the command line
│
└── outputs/
    ├── models/             best_resnet18.pt (trained weights), history.json
    ├── calibration/        temperature.json (T = 0.869)
    └── metrics/            numbers + confusion matrix shown on the website (made by STEP 4 + 5)
```

## What happens when a farmer uploads a photo

```
photo ─► quality_guard ──(not a leaf?)──► "Invalid image" message
              │ ok
              ▼
         predictor:  preprocessing ─► ResNet-18 ─► ÷ temperature ─► softmax ─► Grad-CAM
              │
              ▼
         advice  (crop + language)
              │
              ▼
         app.py sends JSON ─► index.html shows result, % bars, heat map, advice
```

## Setup
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch torchvision pillow scikit-learn matplotlib flask
```

## Run the website
```powershell
python app.py
```
Open http://127.0.0.1:5000. Needs `outputs/models/best_resnet18.pt`.

## Dataset
[PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset) (`raw/color`), tomato and potato leaves only. 3 classes × 1,000 images = 3,000 images, split 70 / 15 / 15 into train / validation / test. The exact folders used are listed in `src/build_dataset.py`.

## Re-run the machine-learning pipeline
Run these from the project folder. (`-m` runs a file inside the `src` package so it can use the shared building blocks.)
```powershell
python -m src.build_dataset path\to\PlantVillage-Dataset\raw\color   # STEP 1
python -m src.prepare_data      # STEP 2
python -m src.train_cnn         # STEP 3  (~17 min on CPU)
python -m src.train_baseline    # STEP 4  (saves outputs/metrics/baseline.json)
python -m src.evaluate          # STEP 5  (saves temperature + website metrics)
python -m src.predict path\to\leaf.jpg
```
To change image size, epochs, learning rate, file paths etc., edit `src/config.py` only.
