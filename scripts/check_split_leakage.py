"""Step 1.5 (check) - is there still leakage between training and test?

For every test image we look for the most similar TRAINING image of the same
class (ResNet-50 fingerprints from step 1.3, cosine similarity) and count:

    close            similarity >= 0.95: the two photos look nearly identical
    close_adjacent   close AND the file numbers differ by at most 10: very likely
                     another photo of the same leaf (same-leaf photos have
                     consecutive numbers)

"close" alone also happens between DIFFERENT leaves (healthy leaves look alike),
so the numbers are compared with two references:
    - classes grouped by the official leaf map (no same-leaf leakage possible):
      this is the natural level for different leaves
    - a plain random split of single images, ignoring leaves (what we avoided)

Output: results/tables/split_leakage_check.csv (one row per class + totals)
Usage:
    .venv\\Scripts\\python.exe scripts\\check_split_leakage.py
"""

import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from group_leaves import parse_name  # noqa: E402
from split_dataset import SEED, SHARES  # noqa: E402
from src.plantvillage import PROJECT_ROOT, RESULTS_DIR  # noqa: E402

TABLES = RESULTS_DIR / "tables"
CLOSE = 0.95
NEAR_NUMBER = 10


def check(rows: list[dict], split_of: dict, emb: np.ndarray, index: dict) -> dict[str, Counter]:
    """Per class: test images, close, close_adjacent."""
    by_class = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_class[r["class"]][split_of[(r["class"], r["file"])]].append(r)
    out = {}
    for cls, sets in sorted(by_class.items()):
        test, train = sets["test"], sets["train"]
        sims = (emb[[index[f"{cls}/{r['file']}"] for r in test]]
                @ emb[[index[f"{cls}/{r['file']}"] for r in train]].T)
        c = Counter(test=len(test))
        for r, j, s in zip(test, sims.argmax(1), sims.max(1)):
            if s < CLOSE:
                continue
            c["close"] += 1
            (sa, na), (sb, nb) = parse_name(r["file"]), parse_name(train[j]["file"])
            if sa == sb and na is not None and nb is not None and abs(na - nb) <= NEAR_NUMBER:
                c["close_adjacent"] += 1
        out[cls] = c
    return out


def main() -> None:
    z = np.load(PROJECT_ROOT / "data" / "cache" / "embeddings_resnet50.npz")
    index = {k: i for i, k in enumerate(z["keys"])}
    emb = z["tta"].astype(np.float32)
    with (TABLES / "split.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    with (TABLES / "leaf_groups.csv").open(encoding="utf-8") as f:
        method = {(r["class"], r["file"]): r["method"] for r in csv.DictReader(f)}

    ours = check(rows, {(r["class"], r["file"]): r["split"] for r in rows}, emb, index)
    rng = np.random.default_rng(SEED)
    names = rng.choice(list(SHARES), size=len(rows), p=list(SHARES.values()))
    plain = check(rows, {(r["class"], r["file"]): n for r, n in zip(rows, names)}, emb, index)

    def grouping(cls):
        kinds = {method[(r["class"], r["file"])] for r in rows if r["class"] == cls}
        return kinds.pop() if len(kinds) == 1 else "mixed"

    def pct(c, key):
        return round(100 * c[key] / c["test"], 1)

    table = []
    for cls in ours:
        table.append({"class": cls, "grouping": grouping(cls), "test_images": ours[cls]["test"],
                      "close_percent": pct(ours[cls], "close"),
                      "close_adjacent_percent": pct(ours[cls], "close_adjacent"),
                      "random_split_close_percent": pct(plain[cls], "close"),
                      "random_split_close_adjacent_percent": pct(plain[cls], "close_adjacent")})
    for label, keep in (("ALL", lambda t: True),
                        ("ALL leaf_map classes", lambda t: t["grouping"] == "leaf_map")):
        a, b = Counter(), Counter()
        for cls in ours:
            if keep({"grouping": grouping(cls)}):
                a += ours[cls]
                b += plain[cls]
        table.append({"class": label, "grouping": "", "test_images": a["test"],
                      "close_percent": pct(a, "close"), "close_adjacent_percent": pct(a, "close_adjacent"),
                      "random_split_close_percent": pct(b, "close"),
                      "random_split_close_adjacent_percent": pct(b, "close_adjacent")})
    with (TABLES / "split_leakage_check.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    print("class | grouping | test | close% | close+adjacent% | random split: close% close+adjacent%")
    for t in table:
        print(f"  {t['class'][:42]:42s} {t['grouping'][:9]:9s} {t['test_images']:5d} "
              f"{t['close_percent']:5.1f} {t['close_adjacent_percent']:5.1f} | "
              f"{t['random_split_close_percent']:5.1f} {t['random_split_close_adjacent_percent']:5.1f}")


if __name__ == "__main__":
    main()
