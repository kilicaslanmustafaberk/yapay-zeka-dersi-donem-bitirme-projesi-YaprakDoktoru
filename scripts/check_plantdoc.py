"""Step 4.4 - check the PlantDoc photos before they are used as a real-life test.

Example:
    .venv\\Scripts\\python.exe scripts\\check_plantdoc.py

PlantDoc photos were collected from the internet, so three things are checked:
1. Can every file be opened as a photo? (broken or non-photo files are dropped)
2. Copies inside PlantDoc: the same photo can appear twice (also in two
   folders). Byte-identical files and near-identical photos (ResNet-50
   similarity >= --same) form one group; one photo per group is kept. If the
   copies are in folders of DIFFERENT classes, the label is unclear and the
   whole group is dropped.
3. Copies of PlantVillage photos: a PlantVillage photo on a website may have
   been collected into PlantDoc. A PlantDoc photo whose most similar
   PlantVillage photo has similarity >= --same is dropped, because our models
   were trained on PlantVillage and the test must be on unseen photos.

The similarity is the one of steps 1.3 and 1.5 (ResNet-50 feature vector,
average of 8 rotated / mirrored views, cosine similarity); the PlantVillage
vectors are read from data/cache/embeddings_resnet50.npz.

Outputs:
    results/tables/plantdoc_check.csv   one row per photo, with 'use' (True / False) and the reason
    data/cache/embeddings_plantdoc.npz  the feature vectors of the readable photos (not
                                        committed; used by split_plantdoc.py and
                                        prepare_backgrounds.py)
"""

import argparse
import csv
import hashlib
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from compute_embeddings import eight_views  # noqa: E402
from src.plantvillage import PROJECT_ROOT, RESULTS_DIR  # noqa: E402

IMAGES = PROJECT_ROOT / "data" / "plantdoc" / "images"
TABLES = RESULTS_DIR / "tables"
PV_EMBEDDINGS = PROJECT_ROOT / "data" / "cache" / "embeddings_resnet50.npz"
PD_EMBEDDINGS = PROJECT_ROOT / "data" / "cache" / "embeddings_plantdoc.npz"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Check PlantDoc photos: broken files, copies, PlantVillage copies.")
    p.add_argument("--same", type=float, default=0.95, help="similarity from which two photos count as the same")
    return p.parse_args()


class Photos(Dataset):
    def __init__(self, files, transform):
        self.files, self.transform = files, transform

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        with Image.open(IMAGES / self.files[i]) as im:
            return self.transform(im.convert("RGB"))


def open_photo(path: Path) -> tuple[int, int] | None:
    """(width, height), or None if the file is not a readable photo."""
    try:
        with Image.open(path) as im:
            im.verify()  # checks the file structure
        with Image.open(path) as im:
            im.convert("RGB").load()  # really decodes the pixels
            return im.size
    except Exception:  # noqa: BLE001 - any failure means "not usable"
        return None


@torch.no_grad()
def embed(files: list[str]) -> np.ndarray:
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
    with (TABLES / "plantdoc_index.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    # 1. Readable?
    for r in rows:
        size = open_photo(IMAGES / r["file"])
        r["width"], r["height"] = size if size else ("", "")
        r["md5"] = hashlib.md5((IMAGES / r["file"]).read_bytes()).hexdigest()
        r["use"], r["reason"] = (True, "") if size else (False, "not a readable photo")
    ok = [r for r in rows if r["use"]]
    print(f"{len(rows)} files, {len(rows) - len(ok)} not readable")

    # 2. Copies inside PlantDoc (same bytes, or similarity >= --same) -> groups
    emb = embed([r["file"] for r in ok])
    np.savez_compressed(PD_EMBEDDINGS, keys=np.array([r["file"] for r in ok]), tta=emb.astype(np.float16))
    parent = list(range(len(ok)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    sims = emb @ emb.T
    for i in range(len(ok)):
        for j in range(i + 1, len(ok)):
            if sims[i, j] >= args.same or ok[i]["md5"] == ok[j]["md5"]:
                parent[find(i)] = find(j)
    groups = defaultdict(list)
    for i in range(len(ok)):
        groups[find(i)].append(i)
    for members in groups.values():
        if len(members) == 1:
            continue
        names = [ok[i]["file"] for i in members]
        if len({ok[i]["class"] for i in members}) > 1:
            for i in members:
                ok[i]["use"], ok[i]["reason"] = False, "copies in folders of different classes: " + " | ".join(names)
        else:
            keep = min(members, key=lambda i: ok[i]["file"])
            for i in members:
                ok[i]["copy_group"] = " | ".join(names)
                if i != keep:
                    ok[i]["use"], ok[i]["reason"] = False, f"copy of {ok[keep]['file']}"

    # 3. Copies of PlantVillage photos
    z = np.load(PV_EMBEDDINGS)
    pv, keys = z["tta"].astype(np.float32), z["keys"]
    for start in range(0, len(ok), 256):
        s = emb[start:start + 256] @ pv.T
        for r, j, v in zip(ok[start:start + 256], s.argmax(1), s.max(1)):
            r["plantvillage_similarity"], r["closest_plantvillage"] = f"{v:.4f}", keys[j]
            if v >= args.same and r["use"]:
                r["use"], r["reason"] = False, "copy of a PlantVillage photo"

    fields = ["plantdoc_set", "plantdoc_folder", "original_name", "file", "class", "bytes", "width",
              "height", "md5", "copy_group", "plantvillage_similarity", "closest_plantvillage", "use", "reason"]
    with (TABLES / "plantdoc_check.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    reasons = defaultdict(int)
    for r in rows:
        reasons[r["reason"].split(":")[0] if r["reason"] else "used"] += 1
    for k, v in sorted(reasons.items(), key=lambda x: -x[1]):
        print(f"{v:5d}  {k}")
    print(f"saved {(TABLES / 'plantdoc_check.csv').relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
