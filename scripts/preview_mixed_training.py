"""Step 4B.3 - show what the step 4B training photos look like before training.

Rows 1-3: one PlantVillage training photo each:
    the original (grey background) | the background-removed twin |
    3 random pastes onto background photos | 2 pastes + strong augmentation
    (= exactly what the model is shown)
Row 4: PlantDoc training photos: as they are, then with strong augmentation.

Output: results/figures/augmentation_preview_4B.png
Usage:
    .venv\\Scripts\\python.exe scripts\\preview_mixed_training.py
"""

import random
import sys
from pathlib import Path

import matplotlib
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from preview_augmentation import to_picture  # noqa: E402
from src.data import (eval_transform, mixed_train_items, open_rgb, paste_on_background,  # noqa: E402
                      read_backgrounds, read_classes, train_transform)
from src.plantvillage import RESULTS_DIR  # noqa: E402

SEED = 42
EXAMPLE_CLASSES = ("Tomato___Early_blight", "Potato___Late_blight", "Pepper,_bell___Bacterial_spot")


def show(ax, picture, title=""):
    ax.imshow(picture if not isinstance(picture, torch.Tensor) else to_picture(picture))
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=8)


def main() -> None:
    random.seed(SEED)
    torch.manual_seed(SEED)
    classes = read_classes("A")
    pv, pd = mixed_train_items("A")
    backgrounds = read_backgrounds()
    strong, plain = train_transform("strong"), eval_transform()
    photos = [next(it for it in pv if classes[it[1]] == c and it[2] is not None) for c in EXAMPLE_CLASSES]

    cols = 7
    fig, axes = plt.subplots(4, cols, figsize=(cols * 1.7, 4 * 1.95))
    for row, (path, _, twin) in enumerate(photos):
        leaf = open_rgb(twin)
        pictures = [(open_rgb(path), "original"), (leaf, "background removed")]
        pictures += [(paste_on_background(leaf, open_rgb(random.choice(backgrounds), 512)), "pasted")
                     for _ in range(3)]
        pictures += [(strong(paste_on_background(leaf, open_rgb(random.choice(backgrounds), 512))),
                      "pasted + strong aug.") for _ in range(2)]
        for col, (pic, title) in enumerate(pictures):
            show(axes[row, col], pic, title if row == 0 else "")
        axes[row, 0].set_ylabel(classes[photos[row][1]].replace("___", "\n").replace(",_bell", ""), fontsize=8)

    pd_examples = random.sample(pd, 4)
    for col in range(cols):
        path, lab, _ = pd_examples[col % 4]  # columns 5-7 repeat the first three photos
        im = open_rgb(path, 512)
        if col < 4:
            show(axes[3, col], plain(im), classes[lab].replace("___", "\n").replace(",_bell", ""))
        else:
            show(axes[3, col], strong(im), "same + strong aug.")
    axes[3, 0].set_ylabel("PlantDoc\ntraining", fontsize=8)
    fig.suptitle("Step 4B training photos (training only; validation and test photos are never changed)",
                 fontsize=10)
    fig.tight_layout()
    out = RESULTS_DIR / "figures" / "augmentation_preview_4B.png"
    fig.savefig(out, dpi=150)
    print(f"saved {out.relative_to(RESULTS_DIR.parent)}")


if __name__ == "__main__":
    main()
