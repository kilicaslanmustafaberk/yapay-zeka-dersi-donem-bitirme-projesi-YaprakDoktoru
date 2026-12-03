"""Step 1.6 - reading the images for training and testing.

Pre-processing (every image, every model, also the desktop app):
    resize to 224x224 pixels -> numbers 0..1 -> normalise with the ImageNet mean
    and standard deviation (the pre-trained models expect exactly this)

Data augmentation (ONLY training images): every time a training photo is used it
is changed a little at random (turned, mirrored, cropped, colours shifted), so
the model sees a slightly different picture in every epoch and learns the
disease, not the exact photo. Validation and test images are never changed.
"""

import csv
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import v2 as T

from src.plantvillage import COLOR_DIR, RESULTS_DIR

TABLES = RESULTS_DIR / "tables"
IMAGE_SIZE = 224
MEAN = (0.485, 0.456, 0.406)  # ImageNet colour averages (red, green, blue)
STD = (0.229, 0.224, 0.225)   # ImageNet colour standard deviations
AUGMENT_LEVELS = ("none", "light", "medium", "strong")


def read_classes(stage: str) -> list[str]:
    """Class names in label order (label = position in the list)."""
    with (TABLES / f"classes_stage_{stage}.csv").open(encoding="utf-8") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: int(r["label"]))
    return [r["class"] for r in rows]


def read_split(stage: str, split: str) -> list[tuple[Path, int]]:
    """(image path, label) for one set ('train', 'val' or 'test') of a stage."""
    label_of = {c: i for i, c in enumerate(read_classes(stage))}
    with (TABLES / "split.csv").open(encoding="utf-8") as f:
        return [(COLOR_DIR / r["class"] / r["file"], label_of[r["class"]])
                for r in csv.DictReader(f)
                if r["split"] == split and r["class"] in label_of]


class LeafDataset(Dataset):
    def __init__(self, samples: list[tuple[Path, int]], transform):
        self.samples, self.transform = samples, transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i):
        path, label = self.samples[i]
        with Image.open(path) as im:
            return self.transform(im.convert("RGB")), label


def _to_model_input() -> list:
    return [T.ToDtype(torch.float32, scale=True), T.Normalize(MEAN, STD)]


def eval_transform() -> T.Compose:
    """Validation, test and the app: no randomness, the whole photo is kept."""
    return T.Compose([T.ToImage(), T.Resize((IMAGE_SIZE, IMAGE_SIZE), antialias=True),
                      *_to_model_input()])


def train_transform(level: str = "medium") -> T.Compose:
    if level not in AUGMENT_LEVELS:
        raise ValueError(f"level must be one of {AUGMENT_LEVELS}")
    if level == "none":
        return eval_transform()
    turns = T.RandomChoice([T.RandomRotation((a, a)) for a in (0, 90, 180, 270)])
    ops = [T.ToImage()]
    if level == "light":
        # leaves were photographed in any orientation: turning / mirroring is natural
        ops += [T.Resize((IMAGE_SIZE, IMAGE_SIZE), antialias=True),
                T.RandomHorizontalFlip(), T.RandomVerticalFlip(), turns]
    elif level == "medium":
        # + zoom into a random part (60-100% of the photo) and small colour changes
        ops += [T.RandomResizedCrop(IMAGE_SIZE, scale=(0.6, 1.0), ratio=(0.85, 1.18), antialias=True),
                T.RandomHorizontalFlip(), T.RandomVerticalFlip(), turns,
                T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02)]
    else:  # strong
        # + stronger zoom and colour changes, tilted view, blur
        ops += [T.RandomResizedCrop(IMAGE_SIZE, scale=(0.4, 1.0), ratio=(0.75, 1.33), antialias=True),
                T.RandomHorizontalFlip(), T.RandomVerticalFlip(), turns,
                T.RandomPerspective(distortion_scale=0.2, p=0.3),
                T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.05),
                T.RandomApply([T.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0))], p=0.3)]
    return T.Compose(ops + _to_model_input())
