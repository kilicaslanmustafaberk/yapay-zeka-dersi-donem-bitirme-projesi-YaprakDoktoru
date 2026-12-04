"""Training on Google Colab (team decision, 4 Dec 2026) - pack everything training needs.

Example:
    .venv\\Scripts\\python.exe scripts\\make_colab_bundle.py

Writes data/colab/colab_paket.zip (not committed) with the same folder layout as the
project, so train.py runs on Colab unchanged:
    src/                      code and small tables (class lists, PlantDoc mapping, ...)
    scripts/train.py
    results/tables/           the split tables that train.py reads
    data/...                  ONLY training and validation photos:
                              PlantVillage colour photos (train + val) of the stage,
                              background-removed twins of the training photos,
                              PlantDoc train + val, background photos, potato train + val
NO test photo is packed (PlantVillage, PlantDoc, potato test sets and the Bangladesh
photos stay on the laptop): the test sets are used once, on the laptop, in step 4B.4.
The script checks this and stops if a test photo would be packed.

Also writes data/colab/colab_paket.sha256: the notebook compares it after copying.
"""

import argparse
import hashlib
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.data import (read_backgrounds, read_classes, read_plantdoc_split,  # noqa: E402
                      read_potato_split, read_split)
from src.plantvillage import PROJECT_ROOT, segmented_paths  # noqa: E402

OUT_DIR = PROJECT_ROOT / "data" / "colab"
TABLES = ["classes_stage_A.csv", "classes_stage_B.csv", "split.csv", "plantdoc_split.csv",
          "plantdoc_backgrounds.csv", "potato_split.csv"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pack code and training / validation photos for Colab.")
    p.add_argument("--stage", default="A", choices=("A", "B"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    files = [p for p in (PROJECT_ROOT / "src").iterdir()
             if p.is_file() and p.suffix in (".py", ".csv", ".json")]
    files.append(PROJECT_ROOT / "scripts" / "train.py")
    files += [PROJECT_ROOT / "results" / "tables" / t for t in TABLES]

    train = read_split(args.stage, "train")
    photos = [p for p, _ in train + read_split(args.stage, "val")]
    train_names = {p.name for p, _ in train}
    for c in read_classes(args.stage):
        photos += [twin for name, twin in segmented_paths(c).items() if name in train_names]
    for split in ("train", "val"):
        photos += [p for p, _ in read_plantdoc_split(args.stage, split)]
        photos += [p for p, _ in read_potato_split(args.stage, split)]
    photos += read_backgrounds()

    # Safety check: no test photo in the package
    test = {p for p, _ in read_split(args.stage, "test")}
    test |= {p for p, _ in read_plantdoc_split(args.stage, "test")}
    test |= {p for p, _ in read_potato_split(args.stage, "test")}
    leaked = [p for p in photos if p in test or "bangladesh" in str(p)]
    if leaked:
        raise SystemExit(f"{len(leaked)} test photos would be packed, e.g. {leaked[0]}")
    if len(set(photos)) != len(photos):
        raise SystemExit("a photo is listed twice")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "colab_paket.zip"
    with zipfile.ZipFile(out, "w") as z:
        for p in files:
            z.write(p, p.relative_to(PROJECT_ROOT).as_posix(), compress_type=zipfile.ZIP_DEFLATED)
        for p in photos:  # photos are already compressed (JPEG): stored as they are
            z.write(p, p.relative_to(PROJECT_ROOT).as_posix(), compress_type=zipfile.ZIP_STORED)
    h = hashlib.sha256()
    with out.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    (OUT_DIR / "colab_paket.sha256").write_text(h.hexdigest() + "\n", encoding="ascii")
    print(f"{len(files)} code / table files + {len(photos)} photos (no test photo) -> "
          f"{out.relative_to(PROJECT_ROOT)}, {out.stat().st_size / 1e6:.0f} MB, SHA-256 {h.hexdigest()}")


if __name__ == "__main__":
    main()
