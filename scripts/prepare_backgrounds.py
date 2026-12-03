"""Step 4B.2 - check the background photos (PlantDoc folders of plants we do not classify).

Example:
    .venv\\Scripts\\python.exe scripts\\prepare_backgrounds.py

During training, PlantVillage leaves (without their grey background) are pasted
onto random parts of these field / garden photos. Before that, each photo is checked:
  1. it opens as a photo                                     (else: dropped)
  2. its short side is at least --min-side pixels            (too small to cut parts from)
  3. it is not a copy of another background photo            (byte-identical, or
                                                              similarity >= --same-copy)
  4. it does not look like any PlantDoc photo of OUR classes (similarity >= --same-class):
     otherwise a copy of a test photo could reach training through the background.
     The limit is the grouping limit of split_plantdoc.py (0.85).
Similarity: the ResNet-50 feature vectors of steps 1.3 / 4.4.

Output: results/tables/plantdoc_backgrounds.csv, one row per photo, with 'use' and the reason.
"""

import argparse
import csv
import hashlib
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_plantdoc import open_photo  # noqa: E402
from compute_embeddings import eight_views  # noqa: E402
from src.plantvillage import PROJECT_ROOT, RESULTS_DIR  # noqa: E402

BACKGROUNDS = PROJECT_ROOT / "data" / "plantdoc" / "backgrounds"
TABLES = RESULTS_DIR / "tables"
PD_EMBEDDINGS = PROJECT_ROOT / "data" / "cache" / "embeddings_plantdoc.npz"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Check the background photos used for pasting leaves.")
    p.add_argument("--min-side", type=int, default=224)
    p.add_argument("--same-copy", type=float, default=0.95, help="similarity from which two backgrounds are copies")
    p.add_argument("--same-class", type=float, default=0.85, help="similarity to a photo of our classes that drops a background")
    return p.parse_args()


class Photos(Dataset):
    def __init__(self, files, transform):
        self.files, self.transform = files, transform

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        with Image.open(BACKGROUNDS / self.files[i]) as im:
            return self.transform(im.convert("RGB"))


@torch.no_grad()
def embed(files: list[str]) -> np.ndarray:
    """Same feature vector as compute_embeddings.py / check_plantdoc.py."""
    weights = models.ResNet50_Weights.IMAGENET1K_V2
    model = models.resnet50(weights=weights)
    model.fc = torch.nn.Identity()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval().to(device)
    out = []
    for x in DataLoader(Photos(files, weights.transforms()), batch_size=32, num_workers=4):
        x = x.to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16):
            f = model(eight_views(x)).float()
        f = torch.nn.functional.normalize(f, dim=1).view(8, x.shape[0], -1)
        out.append(torch.nn.functional.normalize(f.mean(0), dim=1).cpu())
    return torch.cat(out).numpy()


def main() -> None:
    args = parse_args()
    with (TABLES / "plantdoc_backgrounds_index.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    # 1-2. Readable and large enough?
    for r in rows:
        size = open_photo(BACKGROUNDS / r["file"])
        r["width"], r["height"] = size if size else ("", "")
        r["md5"] = hashlib.md5((BACKGROUNDS / r["file"]).read_bytes()).hexdigest()
        if not size:
            r["use"], r["reason"] = False, "not a readable photo"
        elif min(size) < args.min_side:
            r["use"], r["reason"] = False, f"short side below {args.min_side} pixels"
        else:
            r["use"], r["reason"] = True, ""
    ok = [r for r in rows if r["use"]]
    emb = embed([r["file"] for r in ok])

    # 3. Copies among the backgrounds: keep the first (alphabetical) of each pair
    sims = emb @ emb.T
    order = sorted(range(len(ok)), key=lambda i: ok[i]["file"])
    for a_pos, i in enumerate(order):
        if not ok[i]["use"]:
            continue
        for j in order[a_pos + 1:]:
            if ok[j]["use"] and (sims[i, j] >= args.same_copy or ok[i]["md5"] == ok[j]["md5"]):
                ok[j]["use"], ok[j]["reason"] = False, f"copy of {ok[i]['file']}"

    # 4. Too similar to any PlantDoc photo of our classes (any set, also the dropped ones)
    z = np.load(PD_EMBEDDINGS)
    cls_emb, cls_keys = z["tta"].astype(np.float32), z["keys"]
    s = emb @ cls_emb.T
    for r, j, v in zip(ok, s.argmax(1), s.max(1)):
        r["closest_class_photo"], r["class_similarity"] = cls_keys[j], f"{v:.4f}"
        if v >= args.same_class and r["use"]:
            r["use"], r["reason"] = False, "looks like a photo of our classes"

    fields = ["plantdoc_set", "plantdoc_folder", "original_name", "file", "bytes", "width", "height",
              "md5", "closest_class_photo", "class_similarity", "use", "reason"]
    with (TABLES / "plantdoc_backgrounds.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    reasons = {}
    for r in rows:
        key = r["reason"].split(" of ")[0] if r["reason"] else "used"
        reasons[key] = reasons.get(key, 0) + 1
    print(f"{len(rows)} background photos: " + ", ".join(f"{k}: {v}" for k, v in reasons.items()))
    used = [r for r in rows if r["use"]]
    per_folder = {}
    for r in used:
        per_folder[r["plantdoc_folder"]] = per_folder.get(r["plantdoc_folder"], 0) + 1
    print("used per folder:", per_folder)
    print(f"saved {(TABLES / 'plantdoc_backgrounds.csv').relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
