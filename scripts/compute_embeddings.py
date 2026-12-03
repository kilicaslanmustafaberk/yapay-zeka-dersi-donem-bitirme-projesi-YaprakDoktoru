"""Step 1.3 (part 2) - compute an image 'fingerprint' (feature vector) for every
image with an ImageNet-pretrained ResNet-50. Used only to find photos of the
same leaf; NOT one of the project's three classification models.

Each image is shown to the network in 8 orientations (4 rotations x mirror) and
the 8 vectors are averaged, because PlantVillage photographers rotated each
leaf between shots. Vectors are L2-normalised, so the dot product of two
vectors is their cosine similarity (1 = identical direction).

Output (not committed, large): data/cache/embeddings_resnet50.npz
Usage:
    .venv\\Scripts\\python.exe scripts\\compute_embeddings.py
"""

import csv
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.plantvillage import COLOR_DIR, PROJECT_ROOT, RESULTS_DIR  # noqa: E402

OUT = PROJECT_ROOT / "data" / "cache" / "embeddings_resnet50.npz"
BATCH = 64


class Images(Dataset):
    def __init__(self, rows, transform):
        self.rows, self.transform = rows, transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        with Image.open(COLOR_DIR / r["class"] / r["file"]) as im:
            return self.transform(im.convert("RGB"))


def eight_views(x: torch.Tensor) -> torch.Tensor:
    """(B,C,H,W) -> (8B,C,H,W): rotations 0/90/180/270, each also mirrored."""
    views = []
    for k in range(4):
        r = torch.rot90(x, k, dims=(2, 3))
        views += [r, torch.flip(r, dims=(3,))]
    return torch.cat(views)


@torch.no_grad()
def main() -> None:
    rows = list(csv.DictReader((RESULTS_DIR / "tables" / "image_index.csv").open(encoding="utf-8")))
    weights = models.ResNet50_Weights.IMAGENET1K_V2
    model = models.resnet50(weights=weights)
    model.fc = torch.nn.Identity()  # keep the 2048-number feature vector, drop the classifier
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval().to(device)
    loader = DataLoader(Images(rows, weights.transforms()), batch_size=BATCH,
                        num_workers=4, pin_memory=True)

    plain, tta = [], []
    for bi, x in enumerate(loader):
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16):
            f = model(eight_views(x)).float()
        f = torch.nn.functional.normalize(f, dim=1).view(8, x.shape[0], -1)
        plain.append(f[0].cpu())
        tta.append(torch.nn.functional.normalize(f.mean(0), dim=1).cpu())
        if bi % 50 == 0:
            print(f"{bi * BATCH}/{len(rows)}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, plain=torch.cat(plain).numpy().astype(np.float16),
                        tta=torch.cat(tta).numpy().astype(np.float16),
                        keys=np.array([f"{r['class']}/{r['file']}" for r in rows]))
    print(f"saved {OUT.relative_to(PROJECT_ROOT)} ({len(rows)} images)")


if __name__ == "__main__":
    main()
