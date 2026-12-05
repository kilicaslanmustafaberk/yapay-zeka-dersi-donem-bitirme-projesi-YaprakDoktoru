"""Step 4.5 - choose the "I could not recognise it" threshold from VALIDATION predictions.

Example (current models, method trial):
    .venv\\Scripts\\python.exe scripts\\choose_threshold.py --stage A

If the model is not sure, the app shows "tanıyamadım" instead of a disease.
"Not sure" is measured with one of three scores, all computed from the
probabilities the model gives to the classes (one row of predictions_*.csv):

    max_prob   the probability of the first choice                   (high = sure)
    margin     first choice minus second choice                      (high = sure)
    certainty  1 - entropy / log(number of classes)                  (high = sure)
               entropy is large when the probabilities are spread out

Rule (team decision): the threshold is the LOWEST one for which the accepted
predictions (score >= threshold) are at least --target correct. A lower
threshold accepts more photos, so among the thresholds that keep the promise
the lowest one rejects the fewest photos. The best score is the one that keeps
the promise while accepting the most photos (coverage). AUROC (how well the
score separates right from wrong predictions: 0.5 = not at all, 1 = perfectly)
is reported for information.

Only validation predictions are used to choose (the test set is never used to
choose a setting). --check files (for example PlantDoc predictions) are only
reported, never used to choose.

Outputs, results/eval/stage_<A|B>/threshold/<model>_seed<seed>/:
    thresholds.json     per score: AUROC; per target: threshold, coverage, accuracy
                        on validation and (information only) on the --check files
    coverage.png        accuracy of accepted predictions vs share of photos accepted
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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.models import MODEL_NAMES  # noqa: E402
from src.plantvillage import PROJECT_ROOT, RESULTS_DIR  # noqa: E402

SCORES = ("max_prob", "margin", "certainty")
SCORE_TR = {"max_prob": "En yüksek olasılık", "margin": "İlk iki tahmin farkı", "certainty": "Entropiye göre kesinlik"}
COLOURS = {"max_prob": "#257de0", "margin": "#d9822b", "certainty": "#3a9a5b"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Choose the 'not recognised' threshold from validation predictions.")
    p.add_argument("--stage", default="A", choices=("A", "B"))
    p.add_argument("--models", nargs="+", default=list(MODEL_NAMES), choices=MODEL_NAMES)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val", nargs="+", default=["{stage_dir}/{run}/predictions_val.csv"],
                   help="validation prediction files ({stage_dir} and {run} are filled in)")
    p.add_argument("--check", nargs="*", default=["{stage_dir}/plantdoc/{run}/predictions.csv"],
                   help="prediction files only reported, never used to choose")
    p.add_argument("--check-name", default="PlantDoc", help="name of the --check photos in the figure")
    p.add_argument("--targets", nargs="+", type=float, default=[0.90, 0.95, 0.99])
    p.add_argument("--out-dir", type=Path, default=RESULTS_DIR / "eval")
    return p.parse_args()


def read(paths: list[Path]) -> tuple[np.ndarray, np.ndarray]:
    """Class probabilities (photos x classes) and whether the first choice was right."""
    probs, right = [], []
    for path in paths:
        with path.open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                k = sum(1 for key in r if key.startswith("p") and key[1:].isdigit())
                probs.append([float(r[f"p{i}"]) for i in range(k)])
                right.append(r["true_class"] == r["pred_class"])
    return np.array(probs), np.array(right)


def scores(probs: np.ndarray) -> dict[str, np.ndarray]:
    top2 = np.sort(probs, axis=1)[:, -2:]
    p = np.clip(probs, 1e-12, 1)
    entropy = -(p * np.log(p)).sum(1)
    return {"max_prob": top2[:, 1], "margin": top2[:, 1] - top2[:, 0],
            "certainty": 1 - entropy / np.log(probs.shape[1])}


def auroc(score: np.ndarray, right: np.ndarray) -> float:
    """Chance that a random right prediction has a higher score than a random wrong one."""
    if right.all() or not right.any():
        return float("nan")
    order = score.argsort()
    ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    for v in np.unique(score):  # equal scores share their average rank
        same = score == v
        ranks[same] = ranks[same].mean()
    n_r, n_w = right.sum(), (~right).sum()
    return float((ranks[right].sum() - n_r * (n_r + 1) / 2) / (n_r * n_w))


def curve(score: np.ndarray, right: np.ndarray):
    """Accept the k most confident photos, k = 1..n: thresholds, coverage, accuracy."""
    order = np.argsort(-score, kind="stable")
    s, r = score[order], right[order]
    k = np.arange(1, len(s) + 1)
    return s, k / len(s), np.cumsum(r) / k


def choose(score: np.ndarray, right: np.ndarray, target: float) -> float | None:
    """Lowest threshold whose accepted predictions are at least `target` correct."""
    s, _, acc = curve(score, right)
    # Photos with the same score are accepted or rejected together, so only the
    # end of a block of equal scores is a possible cut
    block_end = np.r_[s[:-1] > s[1:], True]
    ok = np.nonzero((acc >= target) & block_end)[0]
    if len(ok) == 0:
        return None
    i = ok[-1]
    return float(s[i])


def at(score: np.ndarray, right: np.ndarray, threshold: float | None) -> dict:
    if threshold is None:
        return {"coverage": 0.0, "accuracy": None}
    accepted = score >= threshold
    return {"coverage": round(float(accepted.mean()), 4),
            "accuracy": round(float(right[accepted].mean()), 4) if accepted.any() else None}


def shown(path: Path) -> str:
    """Path as written in thresholds.json: relative to the project folder when possible,
    so the file holds no personal folder names and reads the same on every computer."""
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def main() -> None:
    args = parse_args()
    stage_dir = args.out_dir / f"stage_{args.stage}"
    for name in args.models:
        run = f"{name}_seed{args.seed}"
        fill = lambda t: Path(t.format(stage_dir=stage_dir, run=run))  # noqa: E731
        val_probs, val_right = read([fill(t) for t in args.val])
        checks = [fill(t) for t in args.check if fill(t).exists()]
        chk_probs, chk_right = read(checks) if checks else (None, None)
        val_s = scores(val_probs)
        chk_s = scores(chk_probs) if checks else None

        result = {"model": name, "validation_files": [shown(fill(t)) for t in args.val],
                  "validation_photos": len(val_right), "validation_accuracy": round(float(val_right.mean()), 4),
                  "check_files": [shown(c) for c in checks], "scores": {}}
        for sc in SCORES:
            entry = {"auroc_validation": round(auroc(val_s[sc], val_right), 4), "targets": {}}
            if checks:
                entry["auroc_check"] = round(auroc(chk_s[sc], chk_right), 4)
            for t in args.targets:
                th = choose(val_s[sc], val_right, t)
                row = {"threshold": None if th is None else round(th, 6), "validation": at(val_s[sc], val_right, th)}
                if checks:
                    row["check_information_only"] = at(chk_s[sc], chk_right, th)
                entry["targets"][f"{t:.2f}"] = row
            result["scores"][sc] = entry
        for t in args.targets:
            key = f"{t:.2f}"
            best = max(SCORES, key=lambda sc: result["scores"][sc]["targets"][key]["validation"]["coverage"])
            result.setdefault("best_score_per_target", {})[key] = best

        out = stage_dir / "threshold" / run
        out.mkdir(parents=True, exist_ok=True)
        (out / "thresholds.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

        plt.rcParams.update({"font.family": "Times New Roman", "font.size": 8})
        panels = [("Doğrulama", val_s, val_right)] + ([(f"{args.check_name} (bilgi amaçlı)", chk_s, chk_right)] if checks else [])
        fig, axes = plt.subplots(1, len(panels), figsize=(17.8 / 2.54, 6.0 / 2.54), layout="constrained",
                                 squeeze=False)
        for ax, (title, sc_dict, right) in zip(axes[0], panels):
            for sc in SCORES:
                _, cov, acc = curve(sc_dict[sc], right)
                ax.plot(cov * 100, acc * 100, color=COLOURS[sc], linewidth=1.5, label=SCORE_TR[sc])
            ax.set_title(title)
            ax.set_xlabel("Kabul edilen fotoğraflar (%)")
            ax.set_ylabel("Kabul edilenlerde doğruluk (%)")
            ax.set_xlim(0, 100)
            ax.grid(color="#dddddd", linewidth=0.5)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
        axes[0][0].legend(frameon=False, loc="lower left")
        fig.savefig(out / "coverage.png", dpi=300)
        plt.close(fig)

        print(f"\n{name}: validation {len(val_right)} photos (accuracy {val_right.mean():.4f})"
              + (f", check {len(chk_right)} photos (information only)" if checks else ""))
        for sc in SCORES:
            e = result["scores"][sc]
            line = f"  {sc:9s} AUROC val {e['auroc_validation']:.3f}" + (f" check {e['auroc_check']:.3f}" if checks else "")
            for key, row in e["targets"].items():
                v = row["validation"]
                line += f" | {key}: t={row['threshold']} val cov {v['coverage']:.3f}"
                if checks:
                    c = row["check_information_only"]
                    line += f" (check cov {c['coverage']:.3f} acc {c['accuracy']})"
            print(line)
        print(f"  best score (most photos accepted): {result['best_score_per_target']}")
    print(f"\nsaved: {stage_dir / 'threshold'}")


if __name__ == "__main__":
    main()
