"""Step 4B.2 - split the PlantDoc photos into training / validation / test sets.

Example:
    .venv\\Scripts\\python.exe scripts\\split_plantdoc.py

    training   (~60%)  the models also learn from these real-life photos
    validation (~20%)  chooses the best epoch during training (team decision)
    test       (~20%)  used ONCE at the end; never used for training or for any choice

Rules (team decisions, 4 Dec 2026):
  - only photos that passed the step 4.4 check (results/tables/plantdoc_check.csv, use = True)
  - one split for all 21 matching classes; Stage A simply uses its classes
  - photos of one class that look very similar (ResNet-50 similarity >= --same, the
    same feature vectors as step 4.4; for example a series of photos of the same plant
    from one website) form a group, and a group goes to ONE set as a whole.
    --same is 0.85: at 0.90 two copies (a different crop of the same photo) were still
    split between test and training; below 0.85 the groups chain together and the
    class ratios break (step 4B.2)
  - pairs found by looking at the most similar test / training photos
    (src/plantdoc_manual_links.csv, e.g. a mirror image of the same photo) are also
    put in one group
  - each class is split on its own (stratified) with a fixed seed, exactly like the
    PlantVillage split of step 1.5: groups are shuffled, sorted from large to small and
    each is given to the set that is furthest below its target share

Outputs:
    results/tables/plantdoc_split.csv           class, file, PlantDoc set, group, split
    results/tables/plantdoc_split_summary.csv   per class: photos, groups, photos per set,
                                                highest similarity between a test photo and
                                                a training photo of the same class
"""

import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.plantvillage import PROJECT_ROOT, RESULTS_DIR, STAGE_A_CROPS  # noqa: E402

TABLES = RESULTS_DIR / "tables"
EMBEDDINGS = PROJECT_ROOT / "data" / "cache" / "embeddings_plantdoc.npz"
MANUAL_LINKS = PROJECT_ROOT / "src" / "plantdoc_manual_links.csv"
SEED = 42
SHARES = {"train": 0.60, "val": 0.20, "test": 0.20}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Split the checked PlantDoc photos into train / val / test.")
    p.add_argument("--same", type=float, default=0.85, help="similarity from which photos are grouped")
    return p.parse_args()


def groups_of(files: list[str], emb: np.ndarray, same: float, links: list[tuple[str, str]]) -> list[int]:
    """Group number of every photo: photos linked by similarity >= same, or by a manual
    link, share a group."""
    parent = list(range(len(files)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    sims = emb @ emb.T
    for i in range(len(files)):
        for j in range(i + 1, len(files)):
            if sims[i, j] >= same:
                parent[find(i)] = find(j)
    position = {f: i for i, f in enumerate(files)}
    for a, b in links:
        if a in position and b in position:
            parent[find(position[a])] = find(position[b])
    roots = sorted({find(i) for i in range(len(files))})
    number = {r: n for n, r in enumerate(roots)}
    return [number[find(i)] for i in range(len(files))]


def split_class(sizes: dict[int, int], rng: np.random.Generator) -> dict[int, str]:
    """Group number -> set name (same placing rule as scripts/split_dataset.py)."""
    ids = sorted(sizes)
    rng.shuffle(ids)
    ids.sort(key=lambda g: sizes[g], reverse=True)  # stable: equal sizes stay shuffled
    total = sum(sizes.values())
    count = dict.fromkeys(SHARES, 0)
    assigned = {}
    for g in ids:
        name = max(SHARES, key=lambda s: (SHARES[s] * total - count[s]) / (SHARES[s] * total))
        assigned[g] = name
        count[name] += sizes[g]
    return assigned


def main() -> None:
    args = parse_args()
    with (TABLES / "plantdoc_check.csv").open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["use"] == "True"]
    with MANUAL_LINKS.open(encoding="utf-8") as f:
        links = [(r["file_a"], r["file_b"]) for r in csv.DictReader(f)]
    z = np.load(EMBEDDINGS)
    index = {k: i for i, k in enumerate(z["keys"])}
    emb = z["tta"].astype(np.float32)

    by_class = defaultdict(list)
    for r in rows:
        by_class[r["class"]].append(r)
    rng = np.random.default_rng(SEED)
    out, summary = [], []
    for cls in sorted(by_class):  # fixed order, so the random numbers are used the same way
        members = by_class[cls]
        e = emb[[index[r["file"]] for r in members]]
        group = groups_of([r["file"] for r in members], e, args.same, links)
        placed = split_class(Counter(group), rng)
        split = [placed[g] for g in group]
        for r, g, s in zip(members, group, split):
            out.append({"class": cls, "file": r["file"], "plantdoc_set": r["plantdoc_set"],
                        "group": f"{cls}:{g}", "split": s})
        # Check: highest similarity between a test photo and a training photo of this class
        test = [i for i, s in enumerate(split) if s == "test"]
        train = [i for i, s in enumerate(split) if s == "train"]
        closest = float((e[test] @ e[train].T).max()) if test and train else None
        c = Counter(split)
        summary.append({"class": cls, "stage": "A" if cls.split("___")[0] in STAGE_A_CROPS else "B",
                        "photos": len(members), "groups": len(set(group)),
                        **{s: c[s] for s in SHARES},
                        "closest_test_train": None if closest is None else round(closest, 4)})

    # Safety checks: every photo placed once, no group in two sets
    assert len(out) == len(rows) == len({r["file"] for r in out})
    sets_of_group = defaultdict(set)
    for r in out:
        sets_of_group[r["group"]].add(r["split"])
    assert all(len(s) == 1 for s in sets_of_group.values()), "a group is in two sets"
    split_of = {r["file"]: r["split"] for r in out}
    for a, b in links:
        assert split_of.get(a) == split_of.get(b), f"manual link split: {a} | {b}"

    with (TABLES / "plantdoc_split.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    with (TABLES / "plantdoc_split_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    for s in summary:
        print(f"  {s['stage']} {s['class'][:45]:45s} {s['photos']:4d} photos, {s['groups']:4d} groups: "
              f"train {s['train']:4d} val {s['val']:3d} test {s['test']:3d} | closest test-train {s['closest_test_train']}")
    for stage, crops in (("A", ("A",)), ("B", ("A", "B"))):
        part = [s for s in summary if s["stage"] in crops]
        tot = {k: sum(s[k] for s in part) for k in ("photos", *SHARES)}
        print(f"Stage {stage}: {len(part)} classes, {tot['photos']} photos -> "
              + ", ".join(f"{k} {tot[k]} ({100 * tot[k] / tot['photos']:.1f}%)" for k in SHARES))


if __name__ == "__main__":
    main()
