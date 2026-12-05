"""Download the original colour PlantVillage images used in this project.

Source : https://github.com/spMohanty/PlantVillage-Dataset (official repository)
Commit : 7f7ecc7e1eaca78107e3affe7cb5abd9427e139a (pinned for reproducibility)
License: CC BY-SA 3.0 (Hughes & Salathe, arXiv:1511.08060)

Only the 27 classes of this project (tomato, potato, bell pepper, apple,
grape, corn) and the leaf grouping file are downloaded, using a partial +
sparse git clone (about 1 GB on disk). Requires git.

Two versions of each photo are downloaded:
    raw/color       the original colour photos (the dataset the models learn from)
    raw/segmented   the same photos with the background removed by the dataset
                    authors; training (step 4B) pastes these leaves onto real
                    field backgrounds

Usage:
    .venv\\Scripts\\python.exe scripts\\download_plantvillage.py          # download + verify
    .venv\\Scripts\\python.exe scripts\\download_plantvillage.py --verify # verify only
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO_URL = "https://github.com/spMohanty/PlantVillage-Dataset"
COMMIT = "7f7ecc7e1eaca78107e3affe7cb5abd9427e139a"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
TARGET = PROJECT_ROOT / "data" / "PlantVillage-Dataset"
COLOR_DIR = TARGET / "raw" / "color"
SEGMENTED_DIR = TARGET / "raw" / "segmented"

SPARSE_PATTERNS = [
    "/README.md",
    "/CITATION.cff",
    "/leaf_grouping/leaf-map.json",
    "/raw/color/Tomato___*/",
    "/raw/color/Potato___*/",
    "/raw/color/Pepper,_bell___*/",
    "/raw/color/Apple___*/",
    "/raw/color/Grape___*/",
    "/raw/color/Corn_(maize)___*/",
    "/raw/segmented/Tomato___*/",
    "/raw/segmented/Potato___*/",
    "/raw/segmented/Pepper,_bell___*/",
    "/raw/segmented/Apple___*/",
    "/raw/segmented/Grape___*/",
    "/raw/segmented/Corn_(maize)___*/",
]

# Image counts per class, counted from the repository at COMMIT.
EXPECTED_COUNTS = {
    "Tomato___Bacterial_spot": 2127,
    "Tomato___Early_blight": 1000,
    "Tomato___Late_blight": 1909,
    "Tomato___Leaf_Mold": 952,
    "Tomato___Septoria_leaf_spot": 1771,
    "Tomato___Spider_mites Two-spotted_spider_mite": 1676,
    "Tomato___Target_Spot": 1404,
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": 5357,
    "Tomato___Tomato_mosaic_virus": 373,
    "Tomato___healthy": 1591,
    "Potato___Early_blight": 1000,
    "Potato___Late_blight": 1000,
    "Potato___healthy": 152,
    "Pepper,_bell___Bacterial_spot": 997,
    "Pepper,_bell___healthy": 1478,
    "Apple___Apple_scab": 630,
    "Apple___Black_rot": 621,
    "Apple___Cedar_apple_rust": 275,
    "Apple___healthy": 1645,
    "Grape___Black_rot": 1180,
    "Grape___Esca_(Black_Measles)": 1383,
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": 1076,
    "Grape___healthy": 423,
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": 513,
    "Corn_(maize)___Common_rust_": 1192,
    "Corn_(maize)___Northern_Leaf_Blight": 985,
    "Corn_(maize)___healthy": 1162,
}
# raw/segmented has the same counts, except one extra file in the Esca folder.
EXPECTED_SEGMENTED = dict(EXPECTED_COUNTS, **{"Grape___Esca_(Black_Measles)": 1384})


def run(cmd: list[str], cwd: Path | None = None) -> None:
    print(">", " ".join(cmd))
    # MSYS_NO_PATHCONV stops Git Bash from turning "/README.md" into a Windows path.
    env = dict(os.environ, MSYS_NO_PATHCONV="1")
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def download() -> None:
    if not (TARGET / ".git").exists():
        TARGET.parent.mkdir(parents=True, exist_ok=True)
        run(["git", "-c", "core.longpaths=true", "clone", "--filter=blob:none",
             "--no-checkout", "--sparse", REPO_URL, str(TARGET)])
    run(["git", "config", "core.longpaths", "true"], cwd=TARGET)
    run(["git", "sparse-checkout", "set", "--no-cone", *SPARSE_PATTERNS], cwd=TARGET)
    run(["git", "checkout", COMMIT], cwd=TARGET)


def verify() -> bool:
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=TARGET,
                          capture_output=True, text=True).stdout.strip()
    print(f"Commit: {head} ({'OK' if head == COMMIT else 'WRONG, expected ' + COMMIT})")
    ok = head == COMMIT
    total, total_bytes = 0, 0
    for name, expected in EXPECTED_COUNTS.items():
        folder = COLOR_DIR / name
        files = [f for f in folder.iterdir() if f.is_file()] if folder.is_dir() else []
        n = len(files)
        total += n
        total_bytes += sum(f.stat().st_size for f in files)
        status = "OK" if n == expected else f"MISMATCH (expected {expected})"
        ok &= n == expected
        print(f"{n:6d}  {name:55s} {status}")
    extra = sorted(p.name for p in COLOR_DIR.iterdir() if p.is_dir() and p.name not in EXPECTED_COUNTS)
    if extra:
        print("Unexpected class folders:", extra)
        ok = False
    seg_total = 0
    for name, expected in EXPECTED_SEGMENTED.items():
        folder = SEGMENTED_DIR / name
        n = sum(1 for f in folder.iterdir() if f.is_file()) if folder.is_dir() else 0
        seg_total += n
        if n != expected:
            print(f"segmented: {n:6d}  {name:55s} MISMATCH (expected {expected})")
            ok = False
    print(f"Segmented (background removed): {seg_total} images")
    leaf_map = TARGET / "leaf_grouping" / "leaf-map.json"
    print(f"leaf-map.json: {'found' if leaf_map.is_file() else 'MISSING'}")
    ok &= leaf_map.is_file()
    print(f"Total: {total} images in {len(EXPECTED_COUNTS)} classes, {total_bytes / 1024**2:.0f} MB")
    print("RESULT:", "OK" if ok else "FAIL")
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--verify", action="store_true", help="only verify, do not download")
    args = parser.parse_args()
    if not args.verify:
        download()
    return 0 if verify() else 1


if __name__ == "__main__":
    sys.exit(main())
