"""Step 1.3 (part 3) - put photos of the same physical leaf into one group, so a
leaf can never be in both the training and the test set (data leakage).

Rule, in order:
  1. Official leaf map: if the dataset's leaf-map.json knows the image, its
     leaf id is the group (67% of our images).
  2. Otherwise, from the file name (e.g. "RS_Rust 2090 copy 2.JPG"):
     - a "unit" = images that are certainly the same leaf: same series name and
       same number. " copy" files are crops of their original, and
       "GHLB Leaf 12 Day 6" / "Day 12" are the same leaf on different days.
     - same-leaf photos have consecutive numbers, so the units of one series are
       sorted by number and joined into runs; a run is cut where the number
       jumps by more than MAX_GAP.
     - a run longer than the size limit is cut at its weakest link: the place
       where two neighbouring units look least alike (cosine similarity of the
       ResNet-50 fingerprints from compute_embeddings.py), repeatedly, until
       every piece fits.
  3. Byte-identical files of the same class always end up in the same group.

The rule's parameters were chosen by running rule 2 on the 14 classes that the
leaf map fully covers (the true leaf is known there) and counting how many
same-leaf image pairs it separates. This check is repeated below and saved.

Outputs:
    results/tables/leaf_groups.csv            class, file, group, method
    results/tables/leaf_groups_summary.csv    per class: images, groups, sizes
    results/tables/grouping_validation.csv    the check on the 14 classes

Usage:
    .venv\\Scripts\\python.exe scripts\\group_leaves.py
"""

import csv
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.plantvillage import PROJECT_ROOT, RESULTS_DIR  # noqa: E402

EMBEDDINGS = PROJECT_ROOT / "data" / "cache" / "embeddings_resnet50.npz"
MAX_GAP = 8          # number jump that always ends a run
MAX_GROUP = 24       # a group has at most 24 images ...
MAX_SHARE = 0.04     # ... and at most 4% of its class
LEAF_NAME = re.compile(r"^(?P<series>.*?leaf)\s*(?P<num>\d+)\b.*$", re.I)
TRAILING_NUMBER = re.compile(r"^(?P<series>.*?)[\s_]*(?P<num>\d+)$")


def parse_name(file_name: str) -> tuple[str, int | None]:
    """'uuid___RS_Rust 2090 copy 2.JPG' -> ('rs_rust', 2090)."""
    s = file_name.split("___")[-1]
    s = re.sub(r"\.(jpe?g|png)$", "", s, flags=re.I)
    s = re.sub(r"\s*copy(\s*\d+)?", "", s, flags=re.I).strip()
    m = LEAF_NAME.match(s) or TRAILING_NUMBER.match(s)
    if not m:
        return s.lower(), None
    return m["series"].strip().lower(), int(m["num"])


def size_limit(class_size: int) -> int:
    return max(1, min(MAX_GROUP, int(MAX_SHARE * class_size)))


def group_by_name(images: list[dict], emb: np.ndarray, limit: int) -> list[list[dict]]:
    """Rule 2 for the images of one class. Returns a list of groups."""
    units = defaultdict(list)
    for r in images:
        units[(r["series"], r["num"]) if r["num"] is not None else ("?", r["file"])].append(r)

    def unit_vector(u):
        v = emb[[r["i"] for r in units[u]]].mean(0)
        return v / np.linalg.norm(v)

    def split(run, out):
        """Cut `run` (list of unit keys) at its weakest link until pieces fit."""
        if len(run) == 1 or sum(len(units[u]) for u in run) <= limit:
            out.append(run)
            return
        vecs = [unit_vector(u) for u in run]
        sims = [float(a @ b) for a, b in zip(vecs, vecs[1:])]
        k = int(np.argmin(sims)) + 1
        split(run[:k], out)
        split(run[k:], out)

    by_series = defaultdict(list)
    for u in units:
        by_series[u[0]].append(u)
    groups = []
    for series, keys in by_series.items():
        if series == "?":  # no number in the name: the image stays alone
            groups += [[u] for u in keys]
            continue
        keys.sort(key=lambda u: u[1])
        runs, cur = [], [keys[0]]
        for u in keys[1:]:
            if u[1] - cur[-1][1] > MAX_GAP:
                runs.append(cur)
                cur = []
            cur.append(u)
        runs.append(cur)
        for run in runs:
            pieces = []
            split(run, pieces)
            groups += pieces
    return [[r for u in g for r in units[u]] for g in groups]


def validate(rows: list[dict], emb: np.ndarray) -> list[dict]:
    """Run rule 2 on classes whose true leaves are all known and measure it."""
    by_class = defaultdict(list)
    for r in rows:
        by_class[r["class"]].append(r)
    out = []
    for cls, images in sorted(by_class.items()):
        if not all(r["leaf_id"] for r in images):
            continue
        group_of = {}
        for gi, g in enumerate(group_by_name(images, emb, size_limit(len(images)))):
            for r in g:
                group_of[r["i"]] = gi
        pairs = separated = 0
        by_leaf = defaultdict(list)
        for r in images:
            by_leaf[r["leaf_id"]].append(group_of[r["i"]])
        for gs in by_leaf.values():
            n = len(gs)
            together = sum(c * (c - 1) // 2 for c in Counter(gs).values())
            pairs += n * (n - 1) // 2
            separated += n * (n - 1) // 2 - together
        sizes = Counter(group_of.values()).values()
        out.append({"class": cls, "images": len(images), "true_leaves": len(by_leaf),
                    "rule_groups": len(sizes), "largest_group": max(sizes),
                    "same_leaf_pairs": pairs, "pairs_separated": separated,
                    "separated_percent": round(100 * separated / pairs, 2)})
    return out


def main() -> None:
    rows = list(csv.DictReader((RESULTS_DIR / "tables" / "image_index.csv").open(encoding="utf-8")))
    z = np.load(EMBEDDINGS)
    keys = [f"{r['class']}/{r['file']}" for r in rows]
    if list(z["keys"]) != keys:
        sys.exit("Embeddings do not match image_index.csv - run compute_embeddings.py again.")
    emb = z["tta"].astype(np.float32)
    for i, r in enumerate(rows):
        r["i"] = i
        r["series"], r["num"] = parse_name(r["file"])

    # Check the rule where the truth is known.
    val = validate(rows, emb)
    out = RESULTS_DIR / "tables"
    with (out / "grouping_validation.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(val[0]))
        w.writeheader()
        w.writerows(val)
    pairs = sum(v["same_leaf_pairs"] for v in val)
    sep = sum(v["pairs_separated"] for v in val)
    print(f"Validation on {len(val)} fully mapped classes: rule 2 separates {sep} of "
          f"{pairs} same-leaf pairs ({100 * sep / pairs:.1f}%)")

    # Build the real groups.
    group = {}
    method = {}
    by_class = defaultdict(list)
    for r in rows:
        by_class[r["class"]].append(r)
    for cls, images in by_class.items():
        for r in images:
            if r["leaf_id"]:
                group[r["i"]] = f"leafmap:{r['leaf_id']}"
                method[r["i"]] = "leaf_map"
        rest = [r for r in images if not r["leaf_id"]]
        for g in group_by_name(rest, emb, size_limit(len(images))):
            nums = [r["num"] for r in g if r["num"] is not None]
            span = f"{min(nums)}-{max(nums)}" if nums else g[0]["file"]
            gid = f"name:{cls}:{g[0]['series']}:{span}"
            for r in g:
                group[r["i"]] = gid
                method[r["i"]] = "file_name+similarity"

    # Rule 3: byte-identical files of one class share a group (union-find).
    parent = {g: g for g in set(group.values())}

    def find(g):
        while parent[g] != g:
            parent[g] = parent[parent[g]]
            g = parent[g]
        return g

    first_with_hash = {}
    merged = 0
    for r in rows:
        k = (r["class"], r["sha256"])
        if k in first_with_hash:
            a, b = find(group[first_with_hash[k]]), find(group[r["i"]])
            if a != b:
                parent[b] = a
                merged += 1
        else:
            first_with_hash[k] = r["i"]
    print(f"Groups merged because of byte-identical files: {merged}")

    with (out / "leaf_groups.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["class", "file", "group", "method"])
        for r in rows:
            w.writerow([r["class"], r["file"], find(group[r["i"]]), method[r["i"]]])

    summary = []
    for cls, images in sorted(by_class.items()):
        sizes = Counter(find(group[r["i"]]) for r in images)
        m = Counter(method[r["i"]] for r in images)
        summary.append({"class": cls, "images": len(images), "groups": len(sizes),
                        "images_by_leaf_map": m["leaf_map"],
                        "images_by_file_name": m["file_name+similarity"],
                        "mean_group_size": round(len(images) / len(sizes), 2),
                        "largest_group": max(sizes.values()),
                        "largest_group_percent": round(100 * max(sizes.values()) / len(images), 2)})
    with (out / "leaf_groups_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    for s in summary:
        print(f"  {s['class'][:45]:45s} {s['images']:5d} images -> {s['groups']:4d} groups "
              f"(largest {s['largest_group']:3d} = {s['largest_group_percent']:4.1f}%)")
    print(f"Total: {len(rows)} images in {len(set(find(g) for g in group.values()))} groups")


if __name__ == "__main__":
    main()
