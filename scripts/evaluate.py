"""Step 4.1 - measure the trained models on the test set (once).

Example:
    .venv\\Scripts\\python.exe scripts\\evaluate.py --stage A

For each model the best checkpoint of step 2.4 / 3.2 / 3.3 is loaded and run on
the validation set and the test set, without data augmentation.

Rule: the test set is measured ONCE. If a model already has test results, it is
skipped (use --force only to repeat exactly the same measurement, never to try
again after changing a model).

Outputs, results/eval/stage_<A|B>/<model>_seed<seed>/:
    predictions_val.csv, predictions_test.csv   one row per photo: true class,
                                                predicted class, confidence and
                                                the probability of every class
    metrics.json            accuracy, macro / weighted precision, recall, F1
    per_class_test.csv      precision, recall, F1 and photo count of every class
    confusion_test.csv      confusion matrix (rows = true class, columns = prediction)
    confusion_test_column.png / confusion_test_wide.png
                            the confusion matrix as a figure for the report
                            (one column = 8.6 cm, two columns = 17.8 cm, 300 dpi)
and results/eval/stage_<A|B>/summary.csv with one row per model and set.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.data import LeafDataset, eval_transform, read_classes, read_split  # noqa: E402
from src.models import MODEL_NAMES, build_model  # noqa: E402
from src.plantvillage import PROJECT_ROOT, RESULTS_DIR  # noqa: E402

NAMES_FILE = PROJECT_ROOT / "src" / "class_names_tr.csv"
CM_COLOURS = ["#ffffff", "#257de0", "#0b2f5c"]  # one hue, light -> dark (readable in grey too)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Measure trained models on the test set.")
    p.add_argument("--stage", default="A", choices=("A", "B"))
    p.add_argument("--models", nargs="+", default=list(MODEL_NAMES), choices=MODEL_NAMES)
    p.add_argument("--seed", type=int, default=42, help="seed of the training run to measure")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--checkpoints-dir", type=Path, default=PROJECT_ROOT / "checkpoints")
    p.add_argument("--out-dir", type=Path, default=RESULTS_DIR / "eval")
    p.add_argument("--force", action="store_true", help="repeat a measurement that already exists")
    p.add_argument("--figures-only", action="store_true",
                   help="only redraw the confusion matrix figures from the saved confusion_test.csv")
    return p.parse_args()


def short_names(classes: list[str]) -> list[str]:
    """Short Turkish class names for the figures, in label order."""
    with NAMES_FILE.open(encoding="utf-8") as f:
        short = {r["class"]: r["short_tr"] for r in csv.DictReader(f)}
    return [short[c] for c in classes]


def load_model(name: str, stage: str, seed: int, classes: list[str], ckpt_root: Path, device):
    path = ckpt_root / f"stage_{stage}" / f"{name}_seed{seed}" / "best.pt"
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if ckpt["classes"] != classes:
        raise SystemExit(f"{path}: class list differs from classes_stage_{stage}.csv")
    model = build_model(name, len(classes), pretrained=False)  # weights come from the checkpoint
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt["epoch"]


@torch.inference_mode()
def predict(model, samples, args, device) -> np.ndarray:
    """Probability of every class for every photo (rows in the order of `samples`)."""
    loader = DataLoader(LeafDataset(samples, eval_transform()), batch_size=args.batch_size,
                        shuffle=False, num_workers=args.workers, pin_memory=device.type == "cuda")
    out = [torch.softmax(model(x.to(device, non_blocking=True)).float(), dim=1).cpu()
           for x, _ in loader]
    return torch.cat(out).numpy()


def confusion_matrix(y_true, y_pred, num_classes: int) -> np.ndarray:
    """cm[i, j] = number of photos of true class i that the model called class j."""
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def per_class(cm: np.ndarray):
    """Precision, recall, F1 and photo count of every class, from the confusion matrix.

    precision = correct / everything the model called this class      (column)
    recall    = correct / every photo that really is this class        (row)
    F1        = 2 * precision * recall / (precision + recall)
    A class with nothing to divide by gets 0.
    """
    tp = np.diag(cm).astype(float)
    called, actual = cm.sum(axis=0), cm.sum(axis=1)
    precision = np.divide(tp, called, out=np.zeros_like(tp), where=called > 0)
    recall = np.divide(tp, actual, out=np.zeros_like(tp), where=actual > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(tp),
                   where=(precision + recall) > 0)
    return precision, recall, f1, actual


def metrics(cm: np.ndarray) -> dict:
    """Accuracy plus macro (every class counts the same) and weighted (classes count by
    their number of photos) averages of precision, recall and F1."""
    p, r, f, n = per_class(cm)
    weights = n / n.sum()
    m = {"photos": int(n.sum()), "accuracy": np.trace(cm) / n.sum(),
         "macro_precision": p.mean(), "macro_recall": r.mean(), "macro_f1": f.mean(),
         "weighted_precision": p @ weights, "weighted_recall": r @ weights, "weighted_f1": f @ weights}
    return {k: v if k == "photos" else round(float(v), 5) for k, v in m.items()}


def write_predictions(path: Path, samples, classes, probs: np.ndarray) -> None:
    pred = probs.argmax(1)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "true_label", "true_class", "pred_label", "pred_class", "confidence",
                    *[f"p{i}" for i in range(len(classes))]])
        for (img, label), pr, row in zip(samples, pred, probs):
            w.writerow([f"{img.parent.name}/{img.name}", label, classes[label], int(pr), classes[pr],
                        f"{row[pr]:.6f}", *[f"{v:.6f}" for v in row]])


def plot_confusion(cm: np.ndarray, labels: list[str], path: Path, width_cm: float,
                   height_cm: float, tick_pt: float, cell_pt: float) -> None:
    """Row-normalised confusion matrix: each row (true class) adds up to 100 %.

    The diagonal is the recall of each class; everything off the diagonal is a mistake.
    """
    pct = cm / cm.sum(axis=1, keepdims=True) * 100
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 8})
    fig, ax = plt.subplots(figsize=(width_cm / 2.54, height_cm / 2.54), layout="constrained")
    im = ax.imshow(pct, cmap=LinearSegmentedColormap.from_list("blue", CM_COLOURS), vmin=0, vmax=100)
    for i, j in zip(*np.nonzero(cm)):
        # "100" only when the whole row is right; 99.6 % is shown as ">99", not rounded up to 100
        if cm[i, j] == cm[i].sum():
            text = "100"
        elif pct[i, j] >= 99:
            text = ">99"
        elif pct[i, j] < 0.5:
            text = "<1"
        else:
            text = f"{pct[i, j]:.0f}"
        ax.text(j, i, text, ha="center", va="center", fontsize=cell_pt,
                color="white" if pct[i, j] > 55 else "black")
    ticks = range(len(labels))
    ax.set_xticks(ticks, labels, rotation=90, fontsize=tick_pt)
    ax.set_yticks(ticks, labels, fontsize=tick_pt)
    ax.set_xlabel("Tahmin edilen sınıf")
    ax.set_ylabel("Gerçek sınıf")
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    bar = fig.colorbar(im, ax=ax, shrink=0.6, pad=0.02)
    bar.set_label("Satırdaki fotoğrafların yüzdesi (%)")
    bar.ax.tick_params(labelsize=tick_pt)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def read_confusion(path: Path) -> np.ndarray:
    with path.open(encoding="utf-8") as f:
        rows = list(csv.reader(f))[1:]
    return np.array([[int(v) for v in row[1:]] for row in rows])


def draw_figures(cm: np.ndarray, labels: list[str], out: Path) -> None:
    plot_confusion(cm, labels, out / "confusion_test_column.png", 8.6, 8.0, tick_pt=6, cell_pt=5)
    plot_confusion(cm, labels, out / "confusion_test_wide.png", 17.8, 13.0, tick_pt=8, cell_pt=8)


def main() -> None:
    args = parse_args()
    if args.figures_only:  # no model is run, the test set is not measured again
        labels = short_names(read_classes(args.stage))
        for name in args.models:
            out = args.out_dir / f"stage_{args.stage}" / f"{name}_seed{args.seed}"
            if (out / "confusion_test.csv").exists():
                draw_figures(read_confusion(out / "confusion_test.csv"), labels, out)
                print(f"redrawn: {out}")
        return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = read_classes(args.stage)
    labels = short_names(classes)
    sets = {s: read_split(args.stage, s) for s in ("val", "test")}
    stage_dir = args.out_dir / f"stage_{args.stage}"
    print(f"stage {args.stage} | {len(classes)} classes | val {len(sets['val'])} "
          f"test {len(sets['test'])} | {torch.cuda.get_device_name() if device.type == 'cuda' else 'CPU'}")

    for name in args.models:
        run = f"{name}_seed{args.seed}"
        out = stage_dir / run
        if (out / "predictions_test.csv").exists() and not args.force:
            print(f"{run}: test set already measured, skipped (see {out})")
            continue
        out.mkdir(parents=True, exist_ok=True)
        model, epoch = load_model(name, args.stage, args.seed, classes, args.checkpoints_dir, device)

        result = {"model": name, "stage": args.stage, "seed": args.seed, "best_epoch": epoch}
        matrices = {}
        for split, samples in sets.items():
            probs = predict(model, samples, args, device)
            write_predictions(out / f"predictions_{split}.csv", samples, classes, probs)
            y_true = np.array([label for _, label in samples])
            matrices[split] = confusion_matrix(y_true, probs.argmax(1), len(classes))
            result[split] = metrics(matrices[split])

        # Per class and confusion matrix: test set only
        cm = matrices["test"]
        p, r, f, n = per_class(cm)
        with (out / "per_class_test.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["label", "class", "name_tr", "photos", "precision", "recall", "f1"])
            for i, c in enumerate(classes):
                w.writerow([i, c, labels[i], int(n[i]), f"{p[i]:.4f}", f"{r[i]:.4f}", f"{f[i]:.4f}"])
        with (out / "confusion_test.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["true \\ predicted", *labels])
            for i, row in enumerate(cm):
                w.writerow([labels[i], *row.tolist()])
        draw_figures(cm, labels, out)
        (out / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

        t, v = result["test"], result["val"]
        print(f"{run} (best epoch {epoch}) | test accuracy {t['accuracy']:.4f} macro F1 {t['macro_f1']:.4f} "
              f"| val accuracy {v['accuracy']:.4f} macro F1 {v['macro_f1']:.4f} | test mistakes "
              f"{int(cm.sum() - np.trace(cm))} of {int(cm.sum())}")
        del model
        torch.cuda.empty_cache()

    # One summary table for every model that has results
    rows = []
    for metrics_file in sorted(stage_dir.glob(f"*_seed{args.seed}/metrics.json")):
        res = json.loads(metrics_file.read_text(encoding="utf-8"))
        for split in ("val", "test"):
            rows.append({"model": res["model"], "seed": res["seed"], "best_epoch": res["best_epoch"],
                         "set": split, **res[split]})
    if rows:
        with (stage_dir / "summary.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"summary: {stage_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()
