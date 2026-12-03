"""Step 1.6 - show what each data augmentation level does to a training photo.

Each row is one training photo: the photo as the model sees it without
augmentation, then 3 random versions for each level (light, medium, strong).

Output: results/figures/augmentation_preview.png
Usage:
    .venv\\Scripts\\python.exe scripts\\preview_augmentation.py
"""

import sys
from pathlib import Path

import matplotlib
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.data import MEAN, STD, eval_transform, read_classes, read_split, train_transform  # noqa: E402
from src.plantvillage import RESULTS_DIR  # noqa: E402

SEED = 42
EXAMPLE_CLASSES = ("Tomato___Early_blight", "Potato___Late_blight", "Pepper,_bell___Bacterial_spot")
COPIES = 3


def to_picture(x: torch.Tensor):
    """Undo the normalisation so the tensor can be shown as a picture."""
    mean, std = torch.tensor(MEAN).view(3, 1, 1), torch.tensor(STD).view(3, 1, 1)
    return (x * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()


def main() -> None:
    torch.manual_seed(SEED)
    classes = read_classes("A")
    train = read_split("A", "train")
    photos = [next(p for p, lab in train if classes[lab] == c) for c in EXAMPLE_CLASSES]
    levels = ("light", "medium", "strong")
    cols = 1 + COPIES * len(levels)

    fig, axes = plt.subplots(len(photos), cols, figsize=(cols * 1.6, len(photos) * 1.75))
    for row, path in enumerate(photos):
        with Image.open(path) as im:
            im = im.convert("RGB")
            pictures = [("no augmentation", eval_transform()(im))]
            for level in levels:
                pictures += [(level, train_transform(level)(im)) for _ in range(COPIES)]
        for col, (title, x) in enumerate(pictures):
            ax = axes[row, col]
            ax.imshow(to_picture(x))
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(title, fontsize=9)
        axes[row, 0].set_ylabel(path.parent.name.replace("___", "\n").replace(",_bell", ""), fontsize=8)
    fig.suptitle("Data augmentation levels (training images only)", fontsize=11)
    fig.tight_layout()
    out = RESULTS_DIR / "figures" / "augmentation_preview.png"
    fig.savefig(out, dpi=150)
    print(f"saved {out.relative_to(RESULTS_DIR.parent)}")


if __name__ == "__main__":
    main()
