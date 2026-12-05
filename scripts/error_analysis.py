"""Step 4.3 - where and why do the models make mistakes?

Example:
    .venv\\Scripts\\python.exe scripts\\error_analysis.py --stage A

Reads the test predictions of step 4.1 (no model is run, the test set is not
measured again) and answers three questions:

1. Which photos are wrong, and are the mistakes independent?
   Photos of the same leaf belong to one leaf group (step 1.3). If several
   mistakes come from one group, they are really one "hard leaf".
2. Does the remaining leakage (step 1.5) make the results look better?
   A test photo has a "training twin" when a training photo of the same class
   looks nearly identical (ResNet-50 similarity >= 0.95) AND its file number is
   at most 10 away (very likely the same leaf; same rule as step 1.5).
   Accuracy is compared on photos with and without a twin.
3. What do the mistakes look like? A figure of example mistakes for the report.

Stage B (step 5.4): the test predictions of scripts/evaluate_B.py are read
(results/eval/stage_B_4B2/), for the seed each model uses in the app:
    .venv\\Scripts\\python.exe scripts\\error_analysis.py --stage B

Outputs, results/eval/stage_A/errors/ (stage B: results/eval/stage_B_4B2/errors/):
    errors_test.csv        every wrong test photo of every model
    error_summary.csv      per model: mistakes, leaf groups behind them,
                           accuracy with / without a training twin
    examples_<model>.png   example mistakes (two-column figure, 300 dpi)
"""

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_split_leakage import CLOSE, NEAR_NUMBER  # noqa: E402
from group_leaves import parse_name  # noqa: E402
from src.data import read_classes  # noqa: E402
from src.models import MODEL_NAMES  # noqa: E402
from src.plantvillage import COLOR_DIR, PROJECT_ROOT, RESULTS_DIR  # noqa: E402

TABLES = RESULTS_DIR / "tables"
NAMES_FILE = PROJECT_ROOT / "src" / "class_names_tr.csv"
# Stage B: the seed of each model used in the app (best validation score, step 5.3, kararlar.md)
APP_SEEDS_B = {"efficientnet_b0": 43, "mobilenet_v2": 44, "simple_cnn": 43}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Analyse the test-set mistakes of the trained models.")
    p.add_argument("--stage", default="A", choices=("A", "B"))
    p.add_argument("--models", nargs="+", default=list(MODEL_NAMES), choices=MODEL_NAMES)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--examples", type=int, default=12, help="example photos per figure")
    p.add_argument("--out-dir", type=Path, default=RESULTS_DIR / "eval")
    return p.parse_args()


def training_twins(split_rows: list[dict], classes: list[str]) -> dict[str, bool]:
    """For every test photo ('class/file'): does it have a training twin? (rule of step 1.5)"""
    z = np.load(PROJECT_ROOT / "data" / "cache" / "embeddings_resnet50.npz")
    index = {k: i for i, k in enumerate(z["keys"])}
    emb = z["tta"].astype(np.float32)
    by_class = defaultdict(lambda: defaultdict(list))
    for r in split_rows:
        if r["class"] in classes:
            by_class[r["class"]][r["split"]].append(r["file"])
    twin = {}
    for cls, sets in by_class.items():
        test, train = sets["test"], sets["train"]
        sims = emb[[index[f"{cls}/{f}"] for f in test]] @ emb[[index[f"{cls}/{f}"] for f in train]].T
        for f, j, s in zip(test, sims.argmax(1), sims.max(1)):
            (sa, na), (sb, nb) = parse_name(f), parse_name(train[j])
            twin[f"{cls}/{f}"] = bool(s >= CLOSE and sa == sb and na is not None and nb is not None
                                      and abs(na - nb) <= NEAR_NUMBER)
    return twin


def read_predictions(args, name: str, classes: list[str]) -> list[dict]:
    """Test predictions of one model in the step 4.1 format (file = 'class/file', labels as numbers)."""
    if args.stage == "A":
        path = args.out_dir / "stage_A" / f"{name}_seed{args.seed}" / "predictions_test.csv"
        with path.open(encoding="utf-8") as f:
            return list(csv.DictReader(f))
    path = args.out_dir / "stage_B_4B2" / f"{name}_seed{APP_SEEDS_B[name]}" / "predictions_plantvillage.csv"
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:  # evaluate_B.py writes the path from the project folder
        r["file"] = "/".join(r["file"].split("/")[-2:])
        r["true_label"], r["pred_label"] = str(classes.index(r["true_class"])), str(classes.index(r["pred_class"]))
    return rows


def plot_examples(errors: list[dict], short: dict, path: Path, count: int) -> None:
    """Example mistakes: one photo per leaf group, most confident mistakes first."""
    seen, chosen = set(), []
    for e in sorted(errors, key=lambda e: -float(e["confidence"])):
        if e["group"] not in seen:
            seen.add(e["group"])
            chosen.append(e)
        if len(chosen) == count:
            break
    cols = 4
    rows = -(-len(chosen) // cols)
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 8})
    fig, axes = plt.subplots(rows, cols, figsize=(17.8 / 2.54, rows * 5.8 / 2.54), layout="constrained")
    for ax in np.atleast_1d(axes).ravel():
        ax.axis("off")
    for ax, e in zip(np.atleast_1d(axes).ravel(), chosen):
        with Image.open(COLOR_DIR / e["file"]) as im:
            ax.imshow(im.convert("RGB"))
        ax.set_title(f"Gerçek: {short[e['true_class']]}\nTahmin: {short[e['pred_class']]}\n"
                     f"Güven: %{float(e['confidence']) * 100:.0f}", fontsize=8)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    classes = read_classes(args.stage)
    with NAMES_FILE.open(encoding="utf-8") as f:
        short = {r["class"]: r["short_tr"] for r in csv.DictReader(f)}
    with (TABLES / "split.csv").open(encoding="utf-8") as f:
        split_rows = list(csv.DictReader(f))
    group = {f"{r['class']}/{r['file']}": r["group"] for r in split_rows}
    twin = training_twins(split_rows, classes)
    stage_dir = args.out_dir / ("stage_A" if args.stage == "A" else "stage_B_4B2")
    out = stage_dir / "errors"
    out.mkdir(parents=True, exist_ok=True)
    n_twin = sum(twin.values())
    print(f"stage {args.stage} | {len(twin)} test photos | {n_twin} with a training twin "
          f"({n_twin / len(twin):.1%})")

    all_errors, summary = [], []
    for name in args.models:
        preds = read_predictions(args, name, classes)
        right = {p["file"]: p["true_label"] == p["pred_label"] for p in preds}
        errors = []
        for p in preds:
            if right[p["file"]]:
                continue
            probs = np.array([float(p[f"p{i}"]) for i in range(len(classes))])
            second = int(np.argsort(probs)[-2])
            errors.append({"model": name, "file": p["file"], "true_class": p["true_class"],
                           "pred_class": p["pred_class"], "confidence": p["confidence"],
                           "true_class_probability": f"{probs[int(p['true_label'])]:.6f}",
                           "true_class_was_second": second == int(p["true_label"]),
                           "group": group[p["file"]], "training_twin": twin[p["file"]]})
        all_errors += errors

        def accuracy(with_twin: bool) -> float:
            files = [f for f in right if twin[f] == with_twin]
            return round(sum(right[f] for f in files) / len(files), 5)

        groups = defaultdict(int)
        for e in errors:
            groups[e["group"]] += 1
        row = {"model": name, "mistakes": len(errors), "leaf_groups": len(groups),
               "largest_group_mistakes": max(groups.values(), default=0),
               "true_class_second": sum(e["true_class_was_second"] for e in errors),
               "mistakes_with_twin": sum(e["training_twin"] for e in errors),
               "accuracy_with_twin": accuracy(True), "accuracy_without_twin": accuracy(False)}
        summary.append(row)
        plot_examples(errors, short, out / f"examples_{name}.png", args.examples)
        print(f"{name:16s} | {row['mistakes']} mistakes from {row['leaf_groups']} leaf groups "
              f"(largest {row['largest_group_mistakes']}) | true class 2nd in {row['true_class_second']} | "
              f"accuracy with twin {row['accuracy_with_twin']:.4f}, without {row['accuracy_without_twin']:.4f}")

    with (out / "errors_test.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_errors[0]))
        w.writeheader()
        w.writerows(all_errors)
    with (out / "error_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
