"""
preprocessing.py - how an image is prepared before it goes into the CNN.

Two recipes:
  * eval_transform  - used for validation, testing and the website:
                      resize -> convert to numbers -> normalise colours.
  * train_transform - used only while training. It also flips, rotates and
                      changes brightness at random ("data augmentation"),
                      so the model sees more variety and does not memorise.
"""
from torchvision import transforms

from src.config import IMG_SIZE, NORMALIZE_MEAN, NORMALIZE_STD


def eval_transform(img_size: int = IMG_SIZE):
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(NORMALIZE_MEAN, NORMALIZE_STD),
    ])


def train_transform(img_size: int = IMG_SIZE):
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.ToTensor(),
        transforms.Normalize(NORMALIZE_MEAN, NORMALIZE_STD),
    ])
