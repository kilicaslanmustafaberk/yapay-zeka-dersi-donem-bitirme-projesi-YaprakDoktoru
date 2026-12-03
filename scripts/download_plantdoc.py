"""Step 4.4 - download the PlantDoc photos whose classes match ours (real-life test).

Example:
    .venv\\Scripts\\python.exe scripts\\download_plantdoc.py

PlantDoc (Singh et al., CoDS-COMAD 2020; CC BY 4.0) contains leaf photos found
on the internet: fields, gardens, hands, several leaves per photo. Our models
are NEVER trained on it; it is used only to measure how well they work on
real-life photos.

Why not a normal 'git clone'? Some file names contain characters Windows does
not allow ('?', '*', ...: they come from web addresses), so git cannot write
them. Instead:
    1. clone only the file list (no photos), at a fixed commit
    2. download only the photos of the matching folders, in one request
    3. write every photo with a safe name: <first 10 letters of its git id>.<ext>
       and keep the original name in results/tables/plantdoc_index.csv

Downloaded files are untrusted: they are only read as bytes and written as
photos; nothing in them is run.

Step 4B.2 adds the folders of 7 plants we do not classify (blueberry, cherry,
peach, raspberry, soybean, squash, strawberry). Their field photos are used only
as BACKGROUNDS: PlantVillage leaves are pasted onto them during training.

Outputs:
    data/plantdoc/images/<train|test>/<PlantDoc folder>/<id>.<ext>        (not committed)
    data/plantdoc/backgrounds/<train|test>/<PlantDoc folder>/<id>.<ext>   (not committed)
    results/tables/plantdoc_index.csv   one row per photo: PlantDoc set, folder,
                                        original name, saved name, size, our class
    results/tables/plantdoc_backgrounds_index.csv   the same for the background photos
"""

import csv
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.plantvillage import PROJECT_ROOT, RESULTS_DIR  # noqa: E402

URL = "https://github.com/pratikkayal/PlantDoc-Dataset.git"
COMMIT = "5467f6012d78d1c446145d5f582da6096f852ae8"  # master on 3 Dec 2026 (last change May 2021)
ROOT = PROJECT_ROOT / "data" / "plantdoc"
REPO = ROOT / "PlantDoc-Dataset"
IMAGES = ROOT / "images"
BACKGROUNDS = ROOT / "backgrounds"
MAPPING = PROJECT_ROOT / "src" / "plantdoc_classes.csv"
INDEX = RESULTS_DIR / "tables" / "plantdoc_index.csv"
BACKGROUND_INDEX = RESULTS_DIR / "tables" / "plantdoc_backgrounds_index.csv"
BACKGROUND_FOLDERS = ("Blueberry leaf", "Cherry leaf", "Peach leaf", "Raspberry leaf", "Soyabean leaf",
                      "Squash Powdery mildew leaf", "Strawberry leaf")


def git(*args: str, stdin: str | None = None) -> str:
    return subprocess.run(["git", "-C", str(REPO), *args], input=stdin, capture_output=True,
                          text=True, encoding="utf-8", check=True).stdout


def main() -> None:
    with MAPPING.open(encoding="utf-8") as f:
        our_class = {r["plantdoc_folder"]: r["class"] for r in csv.DictReader(f)}

    # 1. File list only, no photos
    if not REPO.exists():
        ROOT.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--filter=blob:none", "--no-checkout", URL, str(REPO)], check=True)
    tree = git("ls-tree", "-r", "-z", COMMIT).split("\0")
    files = []  # (git id, 'train'/'test', folder, original name)
    for line in filter(None, tree):
        meta, path = line.split("\t", 1)
        parts = path.split("/")
        if len(parts) == 3 and parts[0] in ("train", "test") and (
                parts[1] in our_class or parts[1] in BACKGROUND_FOLDERS):
            files.append((meta.split()[2], parts[0], parts[1], parts[2]))
    print(f"{len(files)} photos: {len(our_class)} matching folders + {len(BACKGROUND_FOLDERS)} background folders")

    # 2. Download the missing photos in one request
    have = git("cat-file", "--batch-check=%(objectname) %(objecttype)",
               stdin="\n".join(oid for oid, *_ in files) + "\n")
    missing = [line.split()[0] for line in have.splitlines() if line.endswith("missing")]
    if missing:
        print(f"downloading {len(missing)} photos ...")
        git("-c", "fetch.negotiationAlgorithm=noop", "fetch", "-q", "--no-tags",
            "--no-write-fetch-head", "--filter=blob:none", "origin", "--stdin",
            stdin="\n".join(missing) + "\n")

    # 3. Write with safe names
    rows = {INDEX: [], BACKGROUND_INDEX: []}
    for oid, split, folder, name in sorted(files, key=lambda x: (x[1], x[2], x[3])):
        ext = Path(name.split("?")[0]).suffix.lower()
        ext = ext if ext in (".jpg", ".jpeg", ".png") else ".jpg"
        base, index = (IMAGES, INDEX) if folder in our_class else (BACKGROUNDS, BACKGROUND_INDEX)
        saved = base / split / folder / f"{oid[:10]}{ext}"
        if not saved.exists():
            data = subprocess.run(["git", "-C", str(REPO), "cat-file", "blob", oid],
                                  capture_output=True, check=True).stdout
            saved.parent.mkdir(parents=True, exist_ok=True)
            saved.write_bytes(data)
        rows[index].append({"plantdoc_set": split, "plantdoc_folder": folder, "original_name": name,
                            "file": saved.relative_to(base).as_posix(), "bytes": saved.stat().st_size,
                            "class": our_class.get(folder, "")})

    for index, index_rows in rows.items():
        index.parent.mkdir(parents=True, exist_ok=True)
        with index.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(index_rows[0]))
            w.writeheader()
            w.writerows(index_rows)
        print(f"saved {len(index_rows)} photos; index: {index.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
