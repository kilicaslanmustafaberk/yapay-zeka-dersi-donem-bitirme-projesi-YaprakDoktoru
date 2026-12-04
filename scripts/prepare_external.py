"""Step 4B.3b - two extra real-life datasets: download, check, split.

Example:
    .venv\\Scripts\\python.exe scripts\\prepare_external.py --download
    .venv\\Scripts\\python.exe scripts\\prepare_external.py          (files already downloaded)

Datasets (team decisions, 4 Dec 2026; both CC BY 4.0, Mendeley Data):
  1. Indonesia potato  (Shabrina et al., doi:10.17632/ptz377bwb8.1)
       field photos; we use 'Phytopthora' -> Potato___Late_blight (the paper
       describes Phytophthora infestans symptoms) and 'Healthy' -> Potato___healthy.
       Split like PlantDoc: 60% training / 20% validation / 20% test.
  2. Bangladesh tomato (doi:10.17632/74zvtzx9pr.1)
       ONLY the healthy leaves ('Disease_Free'), ONLY as a test of a never-seen
       source ("how often does the model call a healthy leaf diseased?"). The
       disease labels were not used: 30 files are byte-identical in two different
       disease folders and the symptoms are often not visible.
  (A third set, "Tomato Leaf Disease Classification Dataset in Pakistan", was
   checked and rejected: 332 of its 830 raw photos are copies of PlantDoc photos.)

Checks (same ideas as step 4.4):
  - every file opens as a photo
  - byte-identical files: if all copies are in one class one is kept; a file that is
    also in another class of the same dataset (conflicting labels) is dropped
  - copies of PlantVillage or PlantDoc photos (ResNet-50 similarity >= --same) are dropped
Grouping for the split: byte-identical or similarity >= --same (series of shots of
the same plant). The 0.85 limit of PlantDoc cannot be used here: these field photos
are all alike for the feature vector (17,423 potato pairs >= 0.85) and everything
would chain into one group.

Outputs:
    results/tables/potato_split.csv        class, file, group, split, use, reason
    results/tables/bangladesh_healthy.csv  file, use, reason
    data/cache/embeddings_potato.npz, embeddings_bangladesh_healthy.npz   (not committed)
"""

import argparse
import csv
import hashlib
import subprocess
import sys
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_plantdoc import open_photo  # noqa: E402
from compute_embeddings import eight_views  # noqa: E402
from split_plantdoc import split_class  # noqa: E402
from src.plantvillage import PROJECT_ROOT, RESULTS_DIR  # noqa: E402

EXTERNAL = PROJECT_ROOT / "data" / "external"
CACHE = PROJECT_ROOT / "data" / "cache"
TABLES = RESULTS_DIR / "tables"
SEED = 42

POTATO_DIR = EXTERNAL / "indonesia_potato"
POTATO_ZIP = POTATO_DIR / "ptz377bwb8-1.zip"
POTATO_URL = "https://data.mendeley.com/public-api/zip/ptz377bwb8/download/1"
POTATO_BYTES = 753_317_238  # the zip is made by Mendeley, so only its size is checked
POTATO_CLASSES = {"Phytopthora": "Potato___Late_blight", "Healthy": "Potato___healthy"}

BD_DIR = EXTERNAL / "bangladesh_tomato"
BD_RAR = BD_DIR / "TOMATO_LEAF_DATASET.rar"
BD_URL = ("https://data.mendeley.com/public-files/datasets/74zvtzx9pr/files/"
          "cf14e677-07db-48d7-a1a0-89772878159b/file_downloaded")
BD_SHA256 = "a8bdcfa949fad6292f0a81dad44eaba660c76a749f56b73cf8b12c6b649d0286"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Download, check and split the extra real-life datasets.")
    p.add_argument("--download", action="store_true", help="download the two archives if missing")
    p.add_argument("--same", type=float, default=0.95, help="similarity from which two photos count as the same")
    return p.parse_args()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download() -> None:
    for url, path in ((POTATO_URL, POTATO_ZIP), (BD_URL, BD_RAR)):
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            print(f"downloading {path.name} ...")
            urllib.request.urlretrieve(url, path)
    if POTATO_ZIP.stat().st_size != POTATO_BYTES:
        raise SystemExit(f"{POTATO_ZIP.name}: unexpected size")
    if sha256(BD_RAR) != BD_SHA256:
        raise SystemExit(f"{BD_RAR.name}: SHA-256 differs from the one on Mendeley Data")


def extract() -> None:
    """Only the folders we use; paths are checked so nothing is written outside the folder."""
    out_root = POTATO_DIR / "extracted"
    if not out_root.exists():
        with zipfile.ZipFile(POTATO_ZIP) as z:
            for i in z.infolist():
                p = PurePosixPath(i.filename)
                if i.is_dir() or len(p.parts) < 3 or p.parts[1] not in POTATO_CLASSES:
                    continue
                out = out_root / p.parts[1] / p.name
                if out_root.resolve() not in out.resolve().parents:
                    raise SystemExit(f"unsafe path in zip: {i.filename}")
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(z.read(i))
    bd_out = BD_DIR / "extracted"
    if not bd_out.exists():
        bd_out.mkdir(parents=True)
        # Windows 10/11 and Linux tar (libarchive) can read .rar; whole dataset is
        # extracted because the healthy photos are compared with the disease folders
        subprocess.run(["tar", "-xf", str(BD_RAR), "-C", str(bd_out)], check=True)


class Photos(Dataset):
    def __init__(self, paths, transform):
        self.paths, self.transform = paths, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            return self.transform(im.convert("RGB"))


@torch.no_grad()
def embed(paths: list[Path]) -> np.ndarray:
    """Same feature vector as compute_embeddings.py / check_plantdoc.py."""
    weights = models.ResNet50_Weights.IMAGENET1K_V2
    model = models.resnet50(weights=weights)
    model.fc = torch.nn.Identity()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval().to(device)
    out = []
    for x in DataLoader(Photos(paths, weights.transforms()), batch_size=32, num_workers=4):
        x = x.to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16):
            f = model(eight_views(x)).float()
        f = torch.nn.functional.normalize(f, dim=1).view(8, x.shape[0], -1)
        out.append(torch.nn.functional.normalize(f.mean(0), dim=1).cpu())
    return torch.cat(out).numpy()


def closest(emb: np.ndarray, cache_name: str) -> np.ndarray:
    """Highest similarity of every photo to the photos of another dataset."""
    other = np.load(CACHE / cache_name)["tta"].astype(np.float32)
    return np.concatenate([(emb[k:k + 256] @ other.T).max(1) for k in range(0, len(emb), 256)])


def check(rows: list[dict], base: Path, same: float, conflict_md5: set[str]) -> np.ndarray:
    """Fill 'use' / 'reason' of rows (dicts with 'file', 'class'); returns the feature vectors."""
    for r in rows:
        path = base / r["file"]
        r["md5"] = hashlib.md5(path.read_bytes()).hexdigest()
        ok = open_photo(path) is not None
        r["use"], r["reason"] = (True, "") if ok else (False, "not a readable photo")
        if ok and r["md5"] in conflict_md5:
            r["use"], r["reason"] = False, "same file is also in another class (conflicting labels)"
    first = {}
    for r in sorted(rows, key=lambda r: r["file"]):  # byte-identical copies in one class: keep the first
        if r["use"] and r["md5"] in first:
            r["use"], r["reason"] = False, f"copy of {first[r['md5']]}"
        first.setdefault(r["md5"], r["file"])
    emb = embed([base / r["file"] for r in rows])
    for name, cache in (("PlantVillage", "embeddings_resnet50.npz"), ("PlantDoc", "embeddings_plantdoc.npz")):
        for r, v in zip(rows, closest(emb, cache)):
            r[f"{name.lower()}_similarity"] = f"{v:.4f}"
            if v >= same and r["use"]:
                r["use"], r["reason"] = False, f"copy of a {name} photo"
    return emb


def groups(rows: list[dict], emb: np.ndarray, same: float) -> list[int]:
    """Union-find: byte-identical or similarity >= same -> one group."""
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    sims = emb @ emb.T
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            if sims[i, j] >= same or rows[i]["md5"] == rows[j]["md5"]:
                parent[find(i)] = find(j)
    roots = {find(i) for i in range(len(rows))}
    number = {r: n for n, r in enumerate(sorted(roots))}
    return [number[find(i)] for i in range(len(rows))]


def write(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"saved {path.relative_to(PROJECT_ROOT)}")


def main() -> None:
    args = parse_args()
    if args.download:
        download()
    extract()

    # 1. Indonesia potato: check, group, split per class
    base = POTATO_DIR / "extracted"
    rows = [{"class": POTATO_CLASSES[d.name], "file": f"{d.name}/{p.name}"}
            for d in sorted(base.iterdir()) for p in sorted(d.iterdir())]
    by_md5 = defaultdict(set)
    for r in rows:
        by_md5[hashlib.md5((base / r["file"]).read_bytes()).hexdigest()].add(r["class"])
    emb = check(rows, base, args.same, {m for m, c in by_md5.items() if len(c) > 1})
    np.savez_compressed(CACHE / "embeddings_potato.npz", keys=np.array([r["file"] for r in rows]),
                        tta=emb.astype(np.float16))
    rng = np.random.default_rng(SEED)
    for cls in sorted({r["class"] for r in rows}):  # fixed order -> same random numbers
        idx = [i for i, r in enumerate(rows) if r["class"] == cls and r["use"]]
        g = groups([rows[i] for i in idx], emb[idx], args.same)
        placed = split_class(Counter(g), rng)
        for i, gi in zip(idx, g):
            rows[i]["group"], rows[i]["split"] = f"{cls}:{gi}", placed[gi]
    used = [r for r in rows if r["use"]]
    sets_of_group = defaultdict(set)
    for r in used:
        sets_of_group[r["group"]].add(r["split"])
    assert all(len(s) == 1 for s in sets_of_group.values()), "a group is in two sets"
    write(TABLES / "potato_split.csv", rows, ["class", "file", "group", "split", "use", "reason", "md5",
                                              "plantvillage_similarity", "plantdoc_similarity"])
    for cls in sorted({r["class"] for r in rows}):
        c = Counter(r["split"] for r in used if r["class"] == cls)
        n = sum(1 for r in rows if r["class"] == cls)
        print(f"  {cls}: {n} photos, {n - sum(c.values())} dropped -> "
              f"train {c['train']} val {c['val']} test {c['test']}")
    print("  dropped because:", dict(Counter(r["reason"].split(" of ")[0] for r in rows if not r["use"])))

    # 2. Bangladesh: healthy leaves only, test only
    root = BD_DIR / "extracted" / "TOMATO_LEAF_DATASET"
    all_files = [p for p in root.rglob("*") if p.is_file()]
    folder_of_md5 = defaultdict(set)
    for p in all_files:
        folder_of_md5[hashlib.md5(p.read_bytes()).hexdigest()].add(p.parent.name)
    conflict = {m for m, f in folder_of_md5.items() if "Disease_Free" in f and len(f) > 1}
    rows = [{"class": "Tomato___healthy", "file": p.name}
            for p in sorted((root / "Disease_Free").iterdir()) if p.is_file()]
    emb = check(rows, root / "Disease_Free", args.same, conflict)
    np.savez_compressed(CACHE / "embeddings_bangladesh_healthy.npz", keys=np.array([r["file"] for r in rows]),
                        tta=emb.astype(np.float16))
    write(TABLES / "bangladesh_healthy.csv", rows, ["class", "file", "use", "reason", "md5",
                                                    "plantvillage_similarity", "plantdoc_similarity"])
    print(f"  Bangladesh healthy: {len(rows)} photos, {sum(r['use'] for r in rows)} used; dropped because:",
          dict(Counter(r["reason"].split(" of ")[0] for r in rows if not r["use"])))


if __name__ == "__main__":
    main()
