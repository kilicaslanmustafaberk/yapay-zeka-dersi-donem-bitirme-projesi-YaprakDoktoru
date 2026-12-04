"""Step 5.3 - the final test of the Stage B models (27 classes), ONCE.

Example (run once):
    .venv\\Scripts\\python.exe -X utf8 scripts\\evaluate_B.py

Models: checkpoints/stage_B_4B2/<model>_seed<42|43|44>/best.pt
(3 models x 3 seeds, trained with the step 4B2 method by scripts/run_stage_B.py).

The four test sets are the same kind as in step 4B.4, now with all 27 classes
(none of these photos was used in training or to choose the best epoch):
    plantvillage   PlantVillage test photos (split.csv)
    plantdoc       PlantDoc test part (also apple, corn and grape photos now)
    potato         Indonesia potato test part
    bd_healthy     Bangladesh healthy tomato leaves ("false alarm" test)
Measuring code is shared with step 4B.4 (scripts/evaluate_4B.py), so the
numbers are computed exactly the same way.

Rule: each model meets each test set once. Results that already exist are skipped;
--force only repeats exactly the same measurement.

Outputs, results/eval/stage_B_4B2/:
    <model>_seed<seed>/predictions_<set>.csv, per_class_<set>.csv, confusion_<set>.csv,
    <model>_seed<seed>/metrics.json
    all_runs.csv    one row per model, seed and set
    summary.csv     mean and sample standard deviation over the 3 seeds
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
from evaluate import load_model, predict, short_names  # noqa: E402
from evaluate_4B import SETS, measure, save_set, test_sets  # noqa: E402
from src.data import read_classes  # noqa: E402
from src.models import MODEL_NAMES  # noqa: E402
from src.plantvillage import PROJECT_ROOT, RESULTS_DIR  # noqa: E402

STAGE, TAG = "B", "4B2"
SUMMARY_KEYS = ("accuracy", "macro_f1", "wrong_plant", "called_diseased")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Final test of the Stage B models (3 models x 3 seeds).")
    p.add_argument("--models", nargs="+", default=list(MODEL_NAMES), choices=MODEL_NAMES)
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--checkpoints-dir", type=Path, default=PROJECT_ROOT / "checkpoints")
    p.add_argument("--out-dir", type=Path, default=RESULTS_DIR / "eval")
    p.add_argument("--force", action="store_true", help="repeat a measurement that already exists")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = read_classes(STAGE)
    labels = short_names(classes)
    sets = test_sets(STAGE)
    for name, samples in sets.items():
        missing = [p for p, _ in samples if not p.exists()]
        if missing:
            raise SystemExit(f"{name}: {len(missing)} photos missing, e.g. {missing[0]}")
    print(" | ".join(f"{k} {len(v)} photos" for k, v in sets.items()),
          "|", torch.cuda.get_device_name() if device.type == "cuda" else "CPU")

    root = args.out_dir / f"stage_{STAGE}_{TAG}"
    for name in args.models:
        for seed in args.seeds:
            out = root / f"{name}_seed{seed}"
            if (out / "metrics.json").exists() and not args.force:
                print(f"{name} seed {seed}: already measured, skipped (each test set is used once)")
                continue
            out.mkdir(parents=True, exist_ok=True)
            model, epoch = load_model(name, f"{STAGE}_{TAG}", seed, classes, args.checkpoints_dir, device)
            result = {"model": name, "seed": seed, "best_epoch": epoch}
            for set_name, samples in sets.items():
                probs = predict(model, samples, args, device)
                y = np.array([lab for _, lab in samples])
                result[set_name], cm = measure(y, probs, classes)
                save_set(out, set_name, samples, classes, labels, probs, cm)
            (out / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
            print(f"{name:16s} seed {seed} (epoch {epoch:2d}) | " + " | ".join(
                f"{s} acc {result[s]['accuracy']:.3f} F1 {result[s]['macro_f1']:.3f}" for s in SETS[:3])
                + f" | healthy leaf called diseased {result['bd_healthy']['called_diseased']:.1%}")
            del model
            torch.cuda.empty_cache()

    # one row per model, seed and set
    results = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(root.glob("*_seed*/metrics.json"))]
    if not results:
        return
    rows = [{"model": r["model"], "seed": r["seed"], "best_epoch": r["best_epoch"], "set": s, **r[s]}
            for r in results for s in SETS]
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (root / "all_runs.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    # mean and sample standard deviation (ddof=1) over the seeds
    summary = []
    for name in MODEL_NAMES:
        for s in SETS:
            mine = [r for r in rows if r["model"] == name and r["set"] == s]
            if not mine:
                continue
            row = {"model": name, "set": s, "seeds": len(mine)}
            for k in SUMMARY_KEYS:
                vals = [r[k] for r in mine if r.get(k) is not None]
                if vals:
                    row[f"{k}_mean"] = round(float(np.mean(vals)), 5)
                    row[f"{k}_sd"] = round(float(np.std(vals, ddof=1)), 5) if len(vals) > 1 else ""
            summary.append(row)
    fields = list(dict.fromkeys(k for r in summary for k in r))
    with (root / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(summary)
    print(f"saved: {root / 'all_runs.csv'} and {root / 'summary.csv'}")
    for r in summary:
        print(f"  {r['model']:16s} {r['set']:12s} acc {r['accuracy_mean']:.3f} ± {r.get('accuracy_sd') or 0:.3f}"
              f" | F1 {r['macro_f1_mean']:.3f} ± {r.get('macro_f1_sd') or 0:.3f}")


if __name__ == "__main__":
    main()
