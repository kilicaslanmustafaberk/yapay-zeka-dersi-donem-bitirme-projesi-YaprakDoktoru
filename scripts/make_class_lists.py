"""Step 1.4 - fix the class list of each stage and give every class a label number.

A model does not output class names, it outputs one score per label number
(0, 1, 2 ...). This table says which number means which class. Training, testing
and the desktop app all read the same table, so the numbers can never get mixed up.

Stage A: Tomato, Potato, Pepper (bell)       Stage B: Stage A + Apple, Grape, Corn
Classes are sorted alphabetically by folder name; labels are 0, 1, 2 ... in that order.

Outputs:
    results/tables/classes_stage_A.csv
    results/tables/classes_stage_B.csv
    (label, class, crop, disease, images, excluded, used, leaf_groups)
Usage:
    .venv\\Scripts\\python.exe scripts\\make_class_lists.py
"""

import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.plantvillage import (RESULTS_DIR, STAGE_A_CROPS, STAGE_B_CROPS,  # noqa: E402
                              class_names, list_images)

TABLES = RESULTS_DIR / "tables"


def main() -> None:
    with (TABLES / "excluded_images.csv").open(encoding="utf-8") as f:
        excluded = {(r["class"], r["file"]) for r in csv.DictReader(f)}
    groups = defaultdict(set)
    with (TABLES / "leaf_groups.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if (r["class"], r["file"]) not in excluded:
                groups[r["class"]].add(r["group"])

    for stage, crops in (("A", STAGE_A_CROPS), ("B", STAGE_B_CROPS)):
        rows = []
        for label, cls in enumerate(class_names(crops)):
            files = [p.name for p in list_images(cls)]
            n_excl = sum((cls, f) in excluded for f in files)
            crop, disease = cls.split("___")
            rows.append({"label": label, "class": cls, "crop": crop, "disease": disease,
                         "images": len(files), "excluded": n_excl,
                         "used": len(files) - n_excl, "leaf_groups": len(groups[cls])})
        with (TABLES / f"classes_stage_{stage}.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        per_crop = Counter(r["crop"] for r in rows)
        print(f"Stage {stage}: {len(rows)} classes {dict(per_crop)} | "
              f"{sum(r['used'] for r in rows)} images used "
              f"({sum(r['excluded'] for r in rows)} excluded) | "
              f"{sum(r['leaf_groups'] for r in rows)} leaf groups")


if __name__ == "__main__":
    main()
