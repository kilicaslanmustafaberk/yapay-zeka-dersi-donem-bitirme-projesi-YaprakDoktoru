"""Step 4B.4b - save the VALIDATION predictions of a step 4B model (for the threshold).

Example:
    .venv\\Scripts\\python.exe scripts\\predict_val_4B.py --run 4B2 --models mobilenet_v2

The "tanıyamadım" threshold is chosen from validation photos only (never from test
photos). This script runs the model on the two validation sets used in training:
    plantvillage   PlantVillage validation photos (split.csv, 3,430)
    real           real-life validation photos: PlantDoc val + potato val (310)
Photos are prepared exactly as in the app (whole photo, resized to 224 x 224).

Stage B (27 classes, step 5.4):
    .venv\\Scripts\\python.exe scripts\\predict_val_4B.py --stage B --models efficientnet_b0 --seed 43

Outputs, results/eval/stage_A_4B/<run>/<model>_seed42/  (stage B: results/eval/stage_B_4B2/<model>_seed<seed>/):
    predictions_val_plantvillage.csv, predictions_val_real.csv
    (same columns as the test predictions: file, true_class, pred_class, confidence, p0..p14)
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import load_model, predict, short_names  # noqa: E402
from evaluate_4B import RUNS, save_set  # noqa: E402
from src.data import read_classes, read_real_split, read_split  # noqa: E402
from src.models import MODEL_NAMES  # noqa: E402
from src.plantvillage import PROJECT_ROOT, RESULTS_DIR  # noqa: E402
from evaluate import confusion_matrix  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Save validation predictions of a step 4B model.")
    p.add_argument("--stage", default="A", choices=("A", "B"))
    p.add_argument("--run", default="4B2", choices=[r for r in RUNS if r != "old"])
    p.add_argument("--models", nargs="+", default=["mobilenet_v2"], choices=MODEL_NAMES)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--checkpoints-dir", type=Path, default=PROJECT_ROOT / "checkpoints")
    p.add_argument("--out-dir", type=Path, default=RESULTS_DIR / "eval")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = read_classes(args.stage)
    labels = short_names(classes)
    sets = {"val_plantvillage": read_split(args.stage, "val"),
            "val_real": read_real_split(args.stage, "val", ("plantdoc", "potato"))}
    for name in args.models:
        if args.stage == "A":
            out = args.out_dir / "stage_A_4B" / args.run / f"{name}_seed{args.seed}"
        else:  # same folder as the stage B test results (scripts/evaluate_B.py)
            out = args.out_dir / f"stage_B_{args.run}" / f"{name}_seed{args.seed}"
        out.mkdir(parents=True, exist_ok=True)
        model, epoch = load_model(name, args.stage + RUNS[args.run], args.seed, classes,
                                  args.checkpoints_dir, device)
        for set_name, samples in sets.items():
            probs = predict(model, samples, args, device)
            y = np.array([lab for _, lab in samples])
            cm = confusion_matrix(y, probs.argmax(1), len(classes))
            save_set(out, set_name, samples, classes, labels, probs, cm)
            print(f"{args.run} {name} (epoch {epoch}) | {set_name}: {len(samples)} photos, "
                  f"accuracy {(probs.argmax(1) == y).mean():.4f}")
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
