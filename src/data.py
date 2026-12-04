"""Step 1.6 - reading the images for training and testing.

Pre-processing (every image, every model, also the desktop app):
    resize to 224x224 pixels -> numbers 0..1 -> normalise with the ImageNet mean
    and standard deviation (the pre-trained models expect exactly this)

Data augmentation (ONLY training images): every time a training photo is used it
is changed a little at random (turned, mirrored, cropped, colours shifted), so
the model sees a slightly different picture in every epoch and learns the
disease, not the exact photo. Validation and test images are never changed.

Step 4B.3 - training for real-life photos:
    - PlantDoc photos (read_plantdoc_split) are mixed into training
    - background pasting: a PlantVillage leaf without its grey background is pasted
      onto a random part of a field / garden photo (paste_on_background)
"""

import csv
import random
from pathlib import Path

import numpy as np

import torch
from PIL import Image, ImageFilter
from torch.utils.data import Dataset
from torchvision.transforms import v2 as T

from src.plantvillage import COLOR_DIR, PROJECT_ROOT, RESULTS_DIR, segmented_paths

TABLES = RESULTS_DIR / "tables"
PLANTDOC_IMAGES = PROJECT_ROOT / "data" / "plantdoc" / "images"
BACKGROUND_DIR = PROJECT_ROOT / "data" / "plantdoc" / "backgrounds"
POTATO_DIR = PROJECT_ROOT / "data" / "external" / "indonesia_potato" / "extracted"
REAL_SETS = ("plantdoc", "potato")  # real-life photo sets that can be used in training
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


def read_plantdoc_split(stage: str, split: str) -> list[tuple[Path, int]]:
    """(image path, label) of the PlantDoc photos of one set (step 4B.2 split)."""
    label_of = {c: i for i, c in enumerate(read_classes(stage))}
    with (TABLES / "plantdoc_split.csv").open(encoding="utf-8") as f:
        return [(PLANTDOC_IMAGES / r["file"], label_of[r["class"]])
                for r in csv.DictReader(f)
                if r["split"] == split and r["class"] in label_of]


def read_potato_split(stage: str, split: str) -> list[tuple[Path, int]]:
    """(image path, label) of the Indonesia potato photos of one set (step 4B.3b split)."""
    label_of = {c: i for i, c in enumerate(read_classes(stage))}
    with (TABLES / "potato_split.csv").open(encoding="utf-8") as f:
        return [(POTATO_DIR / r["file"], label_of[r["class"]])
                for r in csv.DictReader(f)
                if r["use"] == "True" and r["split"] == split and r["class"] in label_of]


def read_real_split(stage: str, split: str, sets=("plantdoc",)) -> list[tuple[Path, int]]:
    """Real-life photos of one set from the chosen sources (PlantDoc, potato)."""
    readers = {"plantdoc": read_plantdoc_split, "potato": read_potato_split}
    return [s for name in sets for s in readers[name](stage, split)]


def read_backgrounds() -> list[Path]:
    """Background photos that passed the step 4B.2 check (use = True)."""
    with (TABLES / "plantdoc_backgrounds.csv").open(encoding="utf-8") as f:
        return [BACKGROUND_DIR / r["file"] for r in csv.DictReader(f) if r["use"] == "True"]


def open_rgb(path: Path, min_side: int = 0) -> Image.Image:
    """Open a photo as RGB. With min_side a big JPEG is decoded at a smaller size
    (at least min_side pixels), which is much faster; training crops are 224 pixels anyway."""
    with Image.open(path) as im:
        if min_side:
            im.draft("RGB", (min_side, min_side))
        return im.convert("RGB")


def leaf_mask(leaf: Image.Image) -> Image.Image:
    """Where the leaf is (white) in a background-removed photo (black background).
    JPEG noise makes the black not perfectly black, so: threshold, remove specks,
    fill small holes, pull the edge 2 pixels inwards (the leaf's outermost pixels
    are mixed with the black background and would leave a dark outline), soften the
    edge a little so the pasted leaf has no hard cut."""
    mask = Image.fromarray(((np.asarray(leaf).max(axis=2) > 20) * 255).astype(np.uint8))
    mask = mask.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(3))   # specks away
    mask = mask.filter(ImageFilter.MaxFilter(7)).filter(ImageFilter.MinFilter(7))   # holes closed
    mask = mask.filter(ImageFilter.MinFilter(5))                                    # edge 2 px in
    return mask.filter(ImageFilter.GaussianBlur(1.5))


def paste_on_background(leaf: Image.Image, background: Image.Image, size: int = 256) -> Image.Image:
    """Paste the leaf onto a random square part of the background photo.
    The part is 30-100% of the background's short side; the leaf is 70-100% of the picture."""
    w, h = background.size
    side = int(min(w, h) * random.uniform(0.3, 1.0))
    x, y = random.randint(0, w - side), random.randint(0, h - side)
    canvas = background.crop((x, y, x + side, y + side)).resize((size, size), Image.BILINEAR)
    leaf_size = int(size * random.uniform(0.7, 1.0))
    leaf = leaf.resize((leaf_size, leaf_size), Image.BILINEAR)
    pos = (random.randint(0, size - leaf_size), random.randint(0, size - leaf_size))
    canvas.paste(leaf, pos, leaf_mask(leaf))
    return canvas


class MixedTrainDataset(Dataset):
    """Training photos of step 4B.3: PlantVillage + PlantDoc.

    items: (photo path, label, background-removed path or None). For a PlantVillage
    photo that has a background-removed twin, with probability paste_prob the leaf
    is pasted onto a random background photo instead of using the grey-background
    photo. PlantDoc photos (twin None) are used as they are. Then: augmentation."""

    def __init__(self, items, transform, backgrounds: list[Path], paste_prob: float):
        self.items, self.transform = items, transform
        self.backgrounds, self.paste_prob = backgrounds, paste_prob

    def __len__(self) -> int:
        return len(self.items)

    def image(self, i: int) -> Image.Image:
        path, _, twin = self.items[i]
        if twin is not None and random.random() < self.paste_prob:
            return paste_on_background(open_rgb(twin), open_rgb(random.choice(self.backgrounds), 512))
        return open_rgb(path, 512)

    def __getitem__(self, i):
        return self.transform(self.image(i)), self.items[i][1]


def mixed_train_items(stage: str, real_sets=("plantdoc",)) -> tuple[list, list]:
    """(PlantVillage items, real-life photo items) for MixedTrainDataset."""
    classes = read_classes(stage)
    twins = {}
    for c in classes:
        twins.update({(c, name): p for name, p in segmented_paths(c).items()})
    pv = [(p, lab, twins.get((classes[lab], p.name))) for p, lab in read_split(stage, "train")]
    pd = [(p, lab, None) for p, lab in read_real_split(stage, "train", real_sets)]
    return pv, pd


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
