"""Step 4B.4 - the final test of the step 4B models, ONCE, next to the old models.

Example (the team runs it, once):
    .venv\\Scripts\\python.exe scripts\\evaluate_4B.py

Which models ("runs"):
    old   checkpoints/stage_A/      trained on PlantVillage only (steps 2.4 / 3.2 / 3.3)
    4B    checkpoints/stage_A_4B/   + PlantDoc photos and pasted backgrounds (step 4B.3)
    4B2   checkpoints/stage_A_4B2/  + potato photos, best epoch by the average (step 4B.3b, Colab)
Each run has the three models: simple_cnn, mobilenet_v2, efficientnet_b0.

Four test sets (none of these photos was used in training or to choose the best epoch):
    plantvillage   PlantVillage test photos (laboratory, split.csv)            -> 15 classes
    plantdoc       PlantDoc test part (step 4B.2 split; real-life photos)
    potato         Indonesia potato test part (step 4B.3b split; real-life)    -> 2 classes
    bd_healthy     Bangladesh healthy tomato leaves (step 4B.3b; never trained on, a source
                   the models have never seen) -> "false alarm" test: how often does the
                   model call a healthy leaf diseased?
Photos are prepared exactly as in the app (whole photo, resized to 224 x 224).

Rule: each model meets each test set once. Results that already exist are skipped;
--force only repeats exactly the same measurement (never after changing a model).
The old models were measured on the PlantVillage test set in step 4.1; measuring them
again here must give the same numbers (the script checks this) - it is the same
measurement, not a new try.

Averages: macro F1 is taken over the classes that have photos in that test set
(same rule as during training). A model may still predict any of the 15 classes;
such a prediction counts as a mistake.

Outputs, results/eval/stage_A_4B/:
    <run>/<model>_seed42/predictions_<set>.csv   true class, predicted class, confidence,
                                                 probability of every class
    <run>/<model>_seed42/per_class_<set>.csv     precision / recall / F1 / photos per class
    <run>/<model>_seed42/confusion_<set>.csv     rows = true class, columns = prediction
    <run>/<model>_seed42/metrics.json            every set's numbers
    comparison.csv                               one row per run, model and set
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import confusion_matrix, load_model, per_class, predict, short_names  # noqa: E402
from src.data import (TABLES, read_classes, read_plantdoc_split, read_potato_split,  # noqa: E402
                      read_split)
from src.models import MODEL_NAMES  # noqa: E402
from src.plantvillage import PROJECT_ROOT, RESULTS_DIR  # noqa: E402

RUNS = {"old": "", "4B": "_4B", "4B2": "_4B2"}  # run name -> checkpoint folder suffix
BD_DIR = PROJECT_ROOT / "data" / "external" / "bangladesh_tomato" / "extracted" / "TOMATO_LEAF_DATASET" / "Disease_Free"
SETS = ("plantvillage", "plantdoc", "potato", "bd_healthy")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Final test of the step 4B models next to the old ones.")
    p.add_argument("--stage", default="A", choices=("A",))
    p.add_argument("--runs", nargs="+", default=list(RUNS), choices=list(RUNS))
    p.add_argument("--models", nargs="+", default=list(MODEL_NAMES), choices=MODEL_NAMES)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--checkpoints-dir", type=Path, default=PROJECT_ROOT / "checkpoints")
    p.add_argument("--out-dir", type=Path, default=RESULTS_DIR / "eval")
    p.add_argument("--force", action="store_true", help="repeat a measurement that already exists")
    return p.parse_args()


def read_bd_healthy(stage: str) -> list[tuple[Path, int]]:
    """Bangladesh healthy tomato leaves that passed the step 4B.3b check (use = True)."""
    label = read_classes(stage).index("Tomato___healthy")
    with (TABLES / "bangladesh_healthy.csv").open(encoding="utf-8") as f:
        return [(BD_DIR / r["file"], label) for r in csv.DictReader(f) if r["use"] == "True"]


def test_sets(stage: str) -> dict[str, list[tuple[Path, int]]]:
    return {"plantvillage": read_split(stage, "test"),
            "plantdoc": read_plantdoc_split(stage, "test"),
            "potato": read_potato_split(stage, "test"),
            "bd_healthy": read_bd_healthy(stage)}


def plant(class_name: str) -> str:
    return class_name.split("___")[0]


def measure(y: np.ndarray, probs: np.ndarray, classes: list[str]) -> tuple[dict, np.ndarray]:
    """Numbers of one model on one test set."""
    pred, conf = probs.argmax(1), probs.max(1)
    right = pred == y
    cm = confusion_matrix(y, pred, len(classes))
    p, r, f1, n = per_class(cm)
    present = n > 0  # macro average over the classes that have photos in this set
    m = {"photos": int(len(y)),
         "accuracy": float(right.mean()),
         "macro_precision": float(p[present].mean()),
         "macro_recall": float(r[present].mean()),
         "macro_f1": float(f1[present].mean()),
         "classes_in_macro": int(present.sum()),
         "wrong_plant": float(np.mean([plant(classes[a]) != plant(classes[b]) for a, b in zip(y, pred)])),
         "median_confidence_right": float(np.median(conf[right])) if right.any() else None,
         "median_confidence_wrong": float(np.median(conf[~right])) if (~right).any() else None,
         "wrong_above_90": int(((~right) & (conf > 0.9)).sum())}
    if set(np.unique(y)) == {classes.index("Tomato___healthy")}:  # healthy-only set
        healthy = np.array(["healthy" in classes[b] for b in pred])
        m["called_diseased"] = float(1 - healthy.mean())  # false alarm share
    return {k: round(v, 5) if isinstance(v, float) else v for k, v in m.items()}, cm


def save_set(out: Path, name: str, samples, classes, labels, probs, cm) -> None:
    pred = probs.argmax(1)
    with (out / f"predictions_{name}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "true_class", "pred_class", "confidence", *[f"p{i}" for i in range(len(classes))]])
        for (path, lab), pr, row in zip(samples, pred, probs):
            w.writerow([path.relative_to(PROJECT_ROOT).as_posix(), classes[lab], classes[pr],
                        f"{row[pr]:.6f}", *[f"{v:.6f}" for v in row]])
    p, r, f1, n = per_class(cm)
    with (out / f"per_class_{name}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["class", "name_tr", "photos", "precision", "recall", "f1"])
        for i, c in enumerate(classes):
            w.writerow([c, labels[i], int(n[i]), f"{p[i]:.4f}", f"{r[i]:.4f}", f"{f1[i]:.4f}"])
    with (out / f"confusion_{name}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["true \\ predicted", *classes])
        for c, row in zip(classes, cm):
            w.writerow([c, *row.tolist()])


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = read_classes(args.stage)
    labels = short_names(classes)
    sets = test_sets(args.stage)
    for name, samples in sets.items():
        missing = [p for p, _ in samples if not p.exists()]
        if missing:
            raise SystemExit(f"{name}: {len(missing)} photos missing, e.g. {missing[0]}")
    print(" | ".join(f"{k} {len(v)} photos" for k, v in sets.items()),
          "|", torch.cuda.get_device_name() if device.type == "cuda" else "CPU")

    root = args.out_dir / f"stage_{args.stage}_4B"
    for run in args.runs:
        for name in args.models:
            out = root / run / f"{name}_seed{args.seed}"
            if (out / "metrics.json").exists() and not args.force:
                print(f"{run:3s} {name}: already measured, skipped (each test set is used once)")
                continue
            out.mkdir(parents=True, exist_ok=True)
            model, epoch = load_model(name, args.stage + RUNS[run], args.seed, classes,
                                      args.checkpoints_dir, device)
            result = {"run": run, "model": name, "seed": args.seed, "best_epoch": epoch}
            for set_name, samples in sets.items():
                probs = predict(model, samples, args, device)
                y = np.array([lab for _, lab in samples])
                result[set_name], cm = measure(y, probs, classes)
                save_set(out, set_name, samples, classes, labels, probs, cm)
            (out / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
            print(f"{run:3s} {name:16s} (epoch {epoch:2d}) | " + " | ".join(
                f"{s} acc {result[s]['accuracy']:.3f} F1 {result[s]['macro_f1']:.3f}" for s in SETS[:3])
                + f" | healthy leaf called diseased {result['bd_healthy']['called_diseased']:.1%}")

            if run == "old":  # same measurement as step 4.1: the numbers must not change
                old = json.loads((args.out_dir / f"stage_{args.stage}" / f"{name}_seed{args.seed}"
                                  / "metrics.json").read_text(encoding="utf-8"))["test"]
                if abs(old["accuracy"] - result["plantvillage"]["accuracy"]) > 1e-4:
                    print(f"    WARNING: step 4.1 gave accuracy {old['accuracy']}, now "
                          f"{result['plantvillage']['accuracy']} - check before using these numbers")
            del model
            torch.cuda.empty_cache()

    rows = []
    for f in sorted(root.glob(f"*/*_seed{args.seed}/metrics.json")):
        res = json.loads(f.read_text(encoding="utf-8"))
        for s in SETS:
            rows.append({"run": res["run"], "model": res["model"], "best_epoch": res["best_epoch"],
                         "set": s, **{k: v for k, v in res[s].items()}})
    if rows:
        fields = list(dict.fromkeys(k for r in rows for k in r))
        with (root / "comparison.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        print(f"saved: {root / 'comparison.csv'}")


if __name__ == "__main__":
    main()
