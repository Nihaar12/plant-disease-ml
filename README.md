# Plant Disease Detection (ML Pipeline)

A modular PyTorch (`ResNet-18`) and classical ML (`RandomForest` RGB histogram) pipeline for plant leaf disease classification.

## Project Structure
- `src/make_dummy_data.py` — Generates synthetic sample leaf images for quick pipeline verification
- `src/prepare_data.py` — Splits `data/raw` into `train` (70%), `val` (15%), and `test` (15%)
- `src/train_baseline.py` — Trains and evaluates the RGB Histogram + Random Forest baseline
- `src/train_cnn.py` — Fine-tunes a pretrained `ResNet-18` model and saves the best checkpoint
- `src/evaluate.py` — Prints precision, recall, F1-score, and saves a confusion matrix plot
- `src/predict.py` — Runs single-image inference with class confidence probabilities

## Setup
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch torchvision pillow scikit-learn matplotlib