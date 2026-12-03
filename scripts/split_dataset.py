"""Step 1.5 - split the images into training / validation / test sets.

    training   (~70%)  the model learns from these
    validation (~15%)  used during training to choose settings and the best epoch
    test       (~15%)  used ONCE at the end to measure success; never seen before

Rules (team decisions, 3 Dec 2026):
  - one split for all 27 classes; Stage A simply uses its 15 classes, so a Stage A
    test image is also a Stage B test image
  - a leaf group (results/tables/leaf_groups.csv) goes to ONE set as a whole, so
    photos of the same leaf are never in both training and test
  - each class is split on its own (stratified: every set keeps the class ratios)
  - images in results/tables/excluded_images.csv are left out
  - fixed seed: the same split every time

How a class is split: its groups are shuffled with the seed, then sorted from
large to small (big groups are hard to place, so they go first). Each group is
given to the set that is furthest below its target share at that moment.

Outputs:
    results/tables/split.csv           class, file, group, split
    results/tables/split_summary.csv   per class: images and % in each set
Usage:
    .venv\\Scripts\\python.exe scripts\\split_dataset.py
"""

import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.plantvillage import RESULTS_DIR, STAGE_A_CROPS  # noqa: E402

TABLES = RESULTS_DIR / "tables"
SEED = 42
SHARES = {"train": 0.70, "val": 0.15, "test": 0.15}


def split_class(groups: dict[str, list[str]], rng: np.random.Generator) -> dict[str, str]:
    """groups: group id -> files of one class. Returns group id -> set name."""
    ids = sorted(groups)
    rng.shuffle(ids)
    ids.sort(key=lambda g: len(groups[g]), reverse=True)  # stable: equal sizes stay shuffled
    total = sum(len(f) for f in groups.values())
    count = dict.fromkeys(SHARES, 0)
    assigned = {}
    for g in ids:
        # the set with the largest missing share (relative to its target) gets the group
        name = max(SHARES, key=lambda s: (SHARES[s] * total - count[s]) / (SHARES[s] * total))
        assigned[g] = name
        count[name] += len(groups[g])
    return assigned


def main() -> None:
    with (TABLES / "excluded_images.csv").open(encoding="utf-8") as f:
        excluded = {(r["class"], r["file"]) for r in csv.DictReader(f)}
    with (TABLES / "leaf_groups.csv").open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if (r["class"], r["file"]) not in excluded]

    by_class = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_class[r["class"]][r["group"]].append(r["file"])

    rng = np.random.default_rng(SEED)
    split_of = {}
    for cls in sorted(by_class):  # fixed order, so the random numbers are used the same way
        for g, name in split_class(by_class[cls], rng).items():
            for file in by_class[cls][g]:
                split_of[(cls, file)] = name

    # Safety checks: every image placed once, no group in two sets.
    assert len(split_of) == len(rows)
    sets_of_group = defaultdict(set)
    for r in rows:
        sets_of_group[(r["class"], r["group"])].add(split_of[(r["class"], r["file"])])
    assert all(len(s) == 1 for s in sets_of_group.values()), "a group is in two sets"

    with (TABLES / "split.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["class", "file", "group", "split"])
        for r in rows:
            w.writerow([r["class"], r["file"], r["group"], split_of[(r["class"], r["file"])]])

    summary = []
    for cls in sorted(by_class):
        c = Counter(split_of[(cls, f)] for files in by_class[cls].values() for f in files)
        n = sum(c.values())
        summary.append({"class": cls, "stage": "A" if cls.split("___")[0] in STAGE_A_CROPS else "B",
                        "images": n, "groups": len(by_class[cls]),
                        **{s: c[s] for s in SHARES},
                        **{f"{s}_percent": round(100 * c[s] / n, 1) for s in SHARES}})
    with (TABLES / "split_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)

    for s in summary:
        print(f"  {s['class'][:45]:45s} {s['images']:5d}: train {s['train_percent']:4.1f}% "
              f"val {s['val_percent']:4.1f}% test {s['test_percent']:4.1f}%")
    for stage, crops in (("A", ("A",)), ("B", ("A", "B"))):
        part = [s for s in summary if s["stage"] in crops]
        tot = {k: sum(s[k] for s in part) for k in ("images", *SHARES)}
        print(f"Stage {stage}: {len(part)} classes, {tot['images']} images -> "
              + ", ".join(f"{k} {tot[k]} ({100 * tot[k] / tot['images']:.1f}%)" for k in SHARES))

if __name__ == "__main__":
    main()
