"""Step 4.4 - real-life test: measure the trained models on PlantDoc photos.

Example (the team runs it, ONCE, like the test set of step 4.1):
    .venv\\Scripts\\python.exe scripts\\evaluate_plantdoc.py --stage A

The models were trained only on PlantVillage (laboratory photos: one leaf,
plain background). PlantDoc photos come from the internet: fields, gardens,
hands, several leaves. Measuring the same models on them shows how much of the
laboratory success carries over to real life.

Photos: results/tables/plantdoc_check.csv rows with use = True whose class
belongs to the stage (step 4.4 check: no broken files, no copies, no
PlantVillage copies). Each photo is prepared exactly as in the app and in step
4.1 (whole photo, resized to 224x224, nothing cut off).

Averages: PlantDoc has no photos of some of our classes (potato healthy,
tomato target spot) and only 2 of spider mites. The macro average is taken
over the classes with at least --min-photos photos; the accuracy uses every
photo. A model may still PREDICT a class that has no PlantDoc photos; such a
prediction simply counts as a mistake.

Outputs, results/eval/stage_<A|B>/plantdoc/:
    summary.csv                       one row per model, next to its PlantVillage test result
    <model>_seed<seed>/predictions.csv    probability of every class for every photo
    <model>_seed<seed>/metrics.json
    <model>_seed<seed>/per_class.csv      precision / recall / F1, and recall on PlantVillage test
    <model>_seed<seed>/confusion.csv, confusion_column.png, confusion_wide.png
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
from evaluate import confusion_matrix, load_model, per_class, plot_confusion, predict, short_names  # noqa: E402
from src.data import read_classes  # noqa: E402
from src.models import MODEL_NAMES  # noqa: E402
from src.plantvillage import PROJECT_ROOT, RESULTS_DIR  # noqa: E402

IMAGES = PROJECT_ROOT / "data" / "plantdoc" / "images"
CHECK = RESULTS_DIR / "tables" / "plantdoc_check.csv"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Measure the trained models on real-life PlantDoc photos.")
    p.add_argument("--stage", default="A", choices=("A", "B"))
    p.add_argument("--models", nargs="+", default=list(MODEL_NAMES), choices=MODEL_NAMES)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--min-photos", type=int, default=10, help="classes with fewer photos stay out of the macro average")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--checkpoints-dir", type=Path, default=PROJECT_ROOT / "checkpoints")
    p.add_argument("--out-dir", type=Path, default=RESULTS_DIR / "eval")
    p.add_argument("--force", action="store_true", help="repeat a measurement that already exists")
    return p.parse_args()


def plant(class_name: str) -> str:
    return class_name.split("___")[0]


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = read_classes(args.stage)
    labels = short_names(classes)
    label_of = {c: i for i, c in enumerate(classes)}
    with CHECK.open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["use"] == "True" and r["class"] in label_of]
    samples = [(IMAGES / r["file"], label_of[r["class"]]) for r in rows]
    y = np.array([lab for _, lab in samples])
    counts = np.bincount(y, minlength=len(classes))
    in_macro = counts >= args.min_photos
    print(f"stage {args.stage} | {len(samples)} PlantDoc photos | macro average over "
          f"{in_macro.sum()} classes with >= {args.min_photos} photos")

    stage_dir = args.out_dir / f"stage_{args.stage}"
    with (stage_dir / "summary.csv").open(encoding="utf-8") as f:
        lab_test = {r["model"]: r for r in csv.DictReader(f) if r["set"] == "test"}
    out_root = stage_dir / "plantdoc"
    summary = []
    for name in args.models:
        out = out_root / f"{name}_seed{args.seed}"
        if (out / "predictions.csv").exists() and not args.force:
            print(f"{name}: already measured, skipped (the real-life test is used once; --force repeats it)")
            continue
        out.mkdir(parents=True, exist_ok=True)
        model, epoch = load_model(name, args.stage, args.seed, classes, args.checkpoints_dir, device)
        with torch.inference_mode():
            probs = predict(model, samples, args, device)
        pred = probs.argmax(1)
        conf = probs.max(1)
        right = pred == y

        with (out / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["file", "original_name", "true_class", "pred_class", "confidence",
                        *[f"p{i}" for i in range(len(classes))]])
            for r, p, row in zip(rows, pred, probs):
                w.writerow([r["file"], r["original_name"], r["class"], classes[p], f"{row[p]:.6f}",
                            *[f"{v:.6f}" for v in row]])

        cm = confusion_matrix(y, pred, len(classes))
        p, rec, f1, n = per_class(cm)
        with (stage_dir / f"{name}_seed{args.seed}" / "per_class_test.csv").open(encoding="utf-8") as f:
            lab_recall = {r["class"]: r["recall"] for r in csv.DictReader(f)}
        with (out / "per_class.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["class", "name_tr", "photos", "in_macro", "precision", "recall", "f1",
                        "recall_plantvillage_test"])
            for i, c in enumerate(classes):
                w.writerow([c, labels[i], int(n[i]), bool(in_macro[i]), f"{p[i]:.4f}", f"{rec[i]:.4f}",
                            f"{f1[i]:.4f}", lab_recall[c]])
        with (out / "confusion.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["true \\ predicted", *classes])
            for c, row in zip(classes, cm):
                w.writerow([c, *row])
        # A class without PlantDoc photos has an empty row (0 / 0); it is drawn blank (white)
        with np.errstate(invalid="ignore"):
            plot_confusion(cm, labels, out / "confusion_wide.png", 17.8, 13.0, tick_pt=8, cell_pt=8)
            plot_confusion(cm, labels, out / "confusion_column.png", 8.6, 8.0, tick_pt=6, cell_pt=5)

        m = {"model": name, "best_epoch": epoch, "photos": len(samples),
             "accuracy": round(float(right.mean()), 5),
             "macro_precision": round(float(p[in_macro].mean()), 5),
             "macro_recall": round(float(rec[in_macro].mean()), 5),
             "macro_f1": round(float(f1[in_macro].mean()), 5),
             "classes_in_macro": int(in_macro.sum()),
             "wrong_plant": round(float(np.mean([plant(classes[a]) != plant(classes[b])
                                                 for a, b in zip(y, pred)])), 5),
             "median_confidence_right": round(float(np.median(conf[right])), 4) if right.any() else None,
             "median_confidence_wrong": round(float(np.median(conf[~right])), 4) if (~right).any() else None,
             "wrong_above_90": int(((~right) & (conf > 0.9)).sum()),
             "plantvillage_test_accuracy": float(lab_test[name]["accuracy"]),
             "plantvillage_test_macro_f1": float(lab_test[name]["macro_f1"])}
        (out / "metrics.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
        summary.append(m)
        print(f"{name:16s} | PlantDoc accuracy {m['accuracy']:.4f}, macro F1 {m['macro_f1']:.4f} "
              f"(PlantVillage test {m['plantvillage_test_accuracy']:.4f} / {m['plantvillage_test_macro_f1']:.4f}) | "
              f"wrong plant {m['wrong_plant']:.1%} | confidence right {m['median_confidence_right']}, "
              f"wrong {m['median_confidence_wrong']} | {m['wrong_above_90']} mistakes above 90 %")

    if summary:
        path = out_root / "summary.csv"
        old = []
        if path.exists():
            with path.open(encoding="utf-8") as f:
                old = [r for r in csv.DictReader(f) if r["model"] not in {s["model"] for s in summary}]
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(summary[0]))
            w.writeheader()
            w.writerows(old + summary)
        print(f"saved: {out_root}")


if __name__ == "__main__":
    main()
