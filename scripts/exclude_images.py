"""Step 1.3 (part 4) - list the images we will NOT use (team decision, 3 Dec 2026).
The dataset files themselves are never deleted; later steps skip these images.

    1. exact duplicates: of each group of byte-identical files the first file
       (alphabetical order) is kept, the other copies are excluded
    2. a screenshot that is not a leaf photo
    3. two photos of healthy leaves found in the Late blight folder; other
       photos of the same leaves (same "GH_HL Leaf" number) are in Tomato___healthy

Output: results/tables/excluded_images.csv   class, file, reason
Usage:
    .venv\\Scripts\\python.exe scripts\\exclude_images.py
"""

import csv
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.plantvillage import COLOR_DIR, RESULTS_DIR  # noqa: E402

TABLES = RESULTS_DIR / "tables"

# Found by hand in step 1.3 (see results/figures and the step notes).
MANUAL = [
    ("Pepper,_bell___healthy",
     "42f083e2-272d-4f83-ad9a-573ee90e50ec___Screen Shot 2015-05-06 at 4.01.13 PM.png",
     "screenshot, not a leaf photo"),
    ("Tomato___Late_blight",
     "d674cbf6-0cdc-407a-97ea-c3f53f2c51e4___GH_HL Leaf 170.JPG",
     "wrong label: healthy leaf (same leaf as GH_HL Leaf 170.1 in Tomato___healthy)"),
    ("Tomato___Late_blight",
     "cb3bd866-dd84-4f7e-9226-b4a2a2c7f2ae___GH_HL Leaf 173.2.JPG",
     "wrong label: healthy leaf (same leaf as GH_HL Leaf 173.5 in Tomato___healthy)"),
]


def main() -> None:
    excluded = []
    for cls, file, reason in MANUAL:
        if not (COLOR_DIR / cls / file).is_file():
            sys.exit(f"Not found: {cls}/{file}")
        excluded.append((cls, file, reason))

    groups = defaultdict(list)
    with (TABLES / "exact_duplicates.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            groups[r["group"]].append((r["class"], r["file"]))
    for members in groups.values():
        keep, *extra = sorted(members)
        for cls, file in extra:
            excluded.append((cls, file, f"exact duplicate of {keep[1]}"))

    with (TABLES / "excluded_images.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["class", "file", "reason"])
        w.writerows(excluded)
    print(f"Excluded images: {len(excluded)} "
          f"({len(MANUAL)} by hand, {len(excluded) - len(MANUAL)} duplicate copies)")


if __name__ == "__main__":
    main()
