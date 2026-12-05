"""Step 2.1 - one training script for all three models.

Example:
    .venv\\Scripts\\python.exe scripts\\train.py --model mobilenet_v2 --stage A --seed 42

Every epoch (one pass over all training photos):
    1. train: the model sees every training photo once (with data augmentation)
       and its weights are corrected after each batch of 64 photos
    2. validate: accuracy, loss and macro F1 on the validation set (no augmentation)
    3. the numbers are written to history.csv

Team decisions (3 Dec 2026):
    - class-weighted loss: a mistake on a class with few photos counts more
    - best epoch = highest validation macro F1; training stops early when macro F1
      has not improved for PATIENCE epochs (at most 30 epochs)

Outputs:
    checkpoints/stage_<A|B>/<model>_seed<seed>/best.pt   model of the best epoch (not on GitHub)
    results/runs/stage_<A|B>/<model>_seed<seed>/
        config.json    all settings, library versions, timing
        history.csv    numbers of every epoch
        curves.png     training / validation curves
The test set is NOT used here; it is measured once, in step 4.1.

Step 4B.3 - training for real-life photos (team decisions, 4 Dec 2026):
    .venv\\Scripts\\python.exe scripts\\train.py --model mobilenet_v2 --pretrained --tag 4B \\
        --plantdoc-share 0.30 --paste 0.65 --augment strong --patience 8
    - every batch is on average 30% PlantDoc training photos, 70% PlantVillage
      (photos are drawn at random with these chances; one epoch = as many draws as
      there are training photos of both sets together)
    - 65% of the PlantVillage draws: the leaf is pasted onto a field / garden photo
    - after every epoch BOTH validation sets are measured (PlantVillage and PlantDoc);
      the best epoch is the one with the highest PlantDoc validation macro F1
    - outputs go to stage_<A|B>_<tag> folders, so the step 2 models are kept

Step 4B.3b (team decisions, 4 Dec 2026): the real-life photos are PlantDoc + the
Indonesia potato photos (--real-sets plantdoc potato), and the best epoch is the one
with the highest AVERAGE of the PlantVillage and the real-life validation macro F1
(--select-by average): choosing by the small real-life validation set alone picked
early epochs by chance and lost laboratory accuracy for nothing.
    python scripts/train.py --model mobilenet_v2 --pretrained --tag 4B2 --real-sets plantdoc potato \
        --select-by average --plantdoc-share 0.30 --paste 0.65 --augment strong --patience 8
"""

import argparse
import csv
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.data import (AUGMENT_LEVELS, REAL_SETS, LeafDataset, MixedTrainDataset,  # noqa: E402
                      eval_transform, mixed_train_items, read_backgrounds, read_classes,
                      read_real_split, read_split, train_transform)
from src.models import MODEL_NAMES, build_model  # noqa: E402
from src.plantvillage import PROJECT_ROOT, RESULTS_DIR  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train one model on one stage.")
    p.add_argument("--model", required=True, choices=MODEL_NAMES)
    p.add_argument("--stage", default="A", choices=("A", "B"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=30, help="maximum number of epochs")
    p.add_argument("--patience", type=int, default=5, help="stop after this many epochs without a better macro F1")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3, help="highest learning rate")
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--warmup-epochs", type=float, default=1.0)
    p.add_argument("--augment", default="medium", choices=AUGMENT_LEVELS)
    p.add_argument("--pretrained", action="store_true", help="start from ImageNet weights")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=0, help="use only this many photos per set (quick test)")
    p.add_argument("--runs-dir", type=Path, default=RESULTS_DIR / "runs")
    p.add_argument("--checkpoints-dir", type=Path, default=PROJECT_ROOT / "checkpoints")
    # step 4B.3
    p.add_argument("--tag", default="", help="output folders become stage_<stage>_<tag>")
    p.add_argument("--plantdoc-share", type=float, default=0.0,
                   help="average share of real-life training photos in a batch (0 = PlantVillage only)")
    p.add_argument("--paste", type=float, default=0.0,
                   help="chance that a PlantVillage leaf is pasted onto a background photo")
    p.add_argument("--real-sets", nargs="+", default=["plantdoc"], choices=REAL_SETS,
                   help="real-life photo sets (step 4B.3b: plantdoc potato)")
    p.add_argument("--select-by", default="real", choices=("real", "average"),
                   help="best epoch: real-life validation macro F1, or its average with PlantVillage's")
    args = p.parse_args()
    if not 0 <= args.plantdoc_share < 1 or not 0 <= args.paste <= 1:
        p.error("--plantdoc-share must be in [0, 1) and --paste in [0, 1]")
    return args


def set_seed(seed: int) -> None:
    """Fix every random number generator (Python, NumPy, PyTorch CPU and GPU)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id: int) -> None:
    """Each loader worker gets its own, but repeatable, random numbers."""
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


def class_weights(labels: list[int], num_classes: int, chances=None) -> torch.Tensor:
    """weight = total / (number of classes x photos of the class): a class with
    few photos gets a big weight; if all classes were equal every weight is 1.
    With chances (step 4B.3: photos are drawn with different chances) a class's
    share is the sum of the chances of its photos instead of its photo count."""
    share = np.bincount(labels, weights=chances, minlength=num_classes)
    share = share / share.sum()
    return torch.tensor(1 / (num_classes * share), dtype=torch.float32)


def macro_f1(confusion: np.ndarray) -> float:
    """Average of the F1 scores of the classes that have photos in the measured set
    (every class counts the same). In PlantVillage every class has photos; in the
    PlantDoc validation set some classes have none (step 4B.3), they are left out."""
    tp = np.diag(confusion).astype(float)
    precision = np.divide(tp, confusion.sum(0), out=np.zeros_like(tp), where=confusion.sum(0) > 0)
    recall = np.divide(tp, confusion.sum(1), out=np.zeros_like(tp), where=confusion.sum(1) > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros_like(tp), where=(precision + recall) > 0)
    return float(f1[confusion.sum(1) > 0].mean())


def lr_factor(step: int, warmup_steps: int, total_steps: int) -> float:
    """Learning-rate schedule: grow linearly during warm-up, then fall along a cosine curve to 0."""
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * (1 + math.cos(math.pi * progress))


def run_epoch(model, loader, criterion, device, num_classes, optimizer=None, scheduler=None, scaler=None):
    """One pass over a loader. With an optimizer it trains, without it only measures."""
    training = optimizer is not None
    model.train(training)
    total_loss, confusion = 0.0, np.zeros((num_classes, num_classes), dtype=np.int64)
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(x)
                loss = criterion(logits.float(), y)
            if training:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()   # how much each weight is to blame for the error
                scaler.step(optimizer)          # correct the weights a little
                scaler.update()
                scheduler.step()
            total_loss += loss.item() * len(y)
            pred = logits.argmax(1)
            np.add.at(confusion, (y.cpu().numpy(), pred.cpu().numpy()), 1)
    n = confusion.sum()
    return {"loss": total_loss / n, "accuracy": float(np.trace(confusion) / n), "macro_f1": macro_f1(confusion)}


def plot_curves(history: list[dict], best_epoch: int, path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    ep = [h["epoch"] for h in history]
    train_c, val_c, f1_c = "#257de0", "#f47230", "#00b894"
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    a1.plot(ep, [h["train_loss"] for h in history], color=train_c, lw=2, marker="o", ms=4, label="training")
    a1.plot(ep, [h["val_loss"] for h in history], color=val_c, lw=2, marker="o", ms=4, label="validation")
    a1.set_title("Loss (lower is better)")
    a2.plot(ep, [h["train_accuracy"] for h in history], color=train_c, lw=2, marker="o", ms=4, label="training accuracy")
    a2.plot(ep, [h["val_accuracy"] for h in history], color=val_c, lw=2, marker="o", ms=4, label="validation accuracy")
    a2.plot(ep, [h["val_macro_f1"] for h in history], color=f1_c, lw=2, marker="o", ms=4, label="validation macro F1")
    if "pd_val_loss" in history[0]:  # step 4B.3
        pd_c = "#8e44ad"
        a1.plot(ep, [h["pd_val_loss"] for h in history], color=pd_c, lw=2, marker="o", ms=4,
                label="real-life validation")
        a2.plot(ep, [h["pd_val_macro_f1"] for h in history], color=pd_c, lw=2, marker="o", ms=4,
                label="real-life validation macro F1")
    a2.set_title("Accuracy and macro F1 (higher is better)")
    for ax in (a1, a2):
        ax.axvline(best_epoch, color="#888888", ls="--", lw=1)
        ax.text(best_epoch, ax.get_ylim()[1], " best epoch", va="top", fontsize=8, color="#555555")
        ax.set_xlabel("epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, frameon=False)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = read_classes(args.stage)
    mixed = args.plantdoc_share > 0
    if mixed:  # step 4B.3: PlantVillage + real-life photos
        pv_items, pd_items = mixed_train_items(args.stage, args.real_sets)
        pd_val_samples = read_real_split(args.stage, "val", args.real_sets)
    else:
        pv_items, pd_items = [(p, lab, None) for p, lab in read_split(args.stage, "train")], []
        pd_val_samples = []
    val_samples = read_split(args.stage, "val")
    if args.limit:  # quick test: a random but repeatable part of each set
        rng = random.Random(args.seed)
        pv_items, pd_items, val_samples, pd_val_samples = (
            rng.sample(x, min(args.limit, len(x))) for x in (pv_items, pd_items, val_samples, pd_val_samples))
    train_items = pv_items + pd_items
    train_labels = [lab for _, lab, _ in train_items]
    # chance of being drawn: all real-life photos together get plantdoc_share
    chances = ([(1 - args.plantdoc_share) / len(pv_items)] * len(pv_items)
               + ([args.plantdoc_share / len(pd_items)] * len(pd_items) if pd_items else []))

    loader_args = dict(batch_size=args.batch_size, num_workers=args.workers, pin_memory=True,
                       persistent_workers=args.workers > 0, worker_init_fn=seed_worker)
    generator = torch.Generator().manual_seed(args.seed)
    if mixed:
        train_set = MixedTrainDataset(train_items, train_transform(args.augment), read_backgrounds(), args.paste)
        sampler = WeightedRandomSampler(chances, num_samples=len(train_items), replacement=True,
                                        generator=generator)
        train_loader = DataLoader(train_set, sampler=sampler, drop_last=True, **loader_args)
    else:  # exactly the step 2 training
        train_loader = DataLoader(LeafDataset([(p, lab) for p, lab, _ in train_items], train_transform(args.augment)),
                                  shuffle=True, drop_last=True, generator=generator, **loader_args)
    val_loader = DataLoader(LeafDataset(val_samples, eval_transform()), shuffle=False, **loader_args)
    pd_val_loader = (DataLoader(LeafDataset(pd_val_samples, eval_transform()), shuffle=False, **loader_args)
                     if mixed else None)

    model = build_model(args.model, len(classes), pretrained=args.pretrained).to(device)
    weights = class_weights(train_labels, len(classes), chances if mixed else None)
    criterion = torch.nn.CrossEntropyLoss(weight=weights.to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = args.epochs * len(train_loader)
    warmup_steps = max(1, int(args.warmup_epochs * len(train_loader)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: lr_factor(s, warmup_steps, total_steps))
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    name = f"{args.model}_seed{args.seed}"
    stage_dir = f"stage_{args.stage}" + (f"_{args.tag}" if args.tag else "")
    run_dir = args.runs_dir / stage_dir / name
    ckpt_dir = args.checkpoints_dir / stage_dir / name
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    # folders relative to the project folder: no personal folder names in results/runs
    config = {k: (v.resolve().relative_to(PROJECT_ROOT).as_posix() if v.resolve().is_relative_to(PROJECT_ROOT)
                  else str(v)) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(classes=classes, train_images=len(pv_items), val_images=len(val_samples),
                  real_train_images=len(pd_items), real_val_images=len(pd_val_samples),
                  best_epoch_chosen_by=(("real-life validation macro F1" if args.select_by == "real" else
                                         "average of PlantVillage and real-life validation macro F1")
                                        if mixed else "validation macro F1"),
                  class_weights=[round(w, 4) for w in weights.tolist()],
                  parameters=sum(p.numel() for p in model.parameters()),
                  device=torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
                  torch=torch.__version__, python=sys.version.split()[0])
    print(f"{name} | {stage_dir} | {len(classes)} classes | train {len(pv_items)} + real {len(pd_items)} "
          f"| val {len(val_samples)} + real {len(pd_val_samples)} | {config['parameters']:,} parameters "
          f"| {config['device']}")

    history, best, best_epoch, waited, start = [], -1.0, 0, 0, time.time()
    for epoch in range(1, args.epochs + 1):
        t = time.time()
        tr = run_epoch(model, train_loader, criterion, device, len(classes), optimizer, scheduler, scaler)
        va = run_epoch(model, val_loader, criterion, device, len(classes))
        pd = run_epoch(model, pd_val_loader, criterion, device, len(classes)) if mixed else {}
        row = {"epoch": epoch, "lr": round(optimizer.param_groups[0]["lr"], 8),
               **{f"train_{k}": round(v, 5) for k, v in tr.items()},
               **{f"val_{k}": round(v, 5) for k, v in va.items()},
               **{f"pd_val_{k}": round(v, 5) for k, v in pd.items()},
               "seconds": round(time.time() - t, 1)}
        history.append(row)
        if not mixed:
            score = va["macro_f1"]
        elif args.select_by == "real":
            score = pd["macro_f1"]
        else:
            score = (va["macro_f1"] + pd["macro_f1"]) / 2
        improved = score > best
        if improved:
            best, best_epoch, waited = score, epoch, 0
            torch.save({"model": args.model, "stage": args.stage, "classes": classes, "epoch": epoch,
                        "val": va, "plantdoc_val": pd, "state_dict": model.state_dict()}, ckpt_dir / "best.pt")
        else:
            waited += 1
        pd_text = (f" | real val loss {pd['loss']:.4f} acc {pd['accuracy']:.4f} macro F1 {pd['macro_f1']:.4f}"
                   if mixed else "")
        print(f"epoch {epoch:2d} | train loss {tr['loss']:.4f} acc {tr['accuracy']:.4f} | "
              f"val loss {va['loss']:.4f} acc {va['accuracy']:.4f} macro F1 {va['macro_f1']:.4f}{pd_text}"
              f"{'  * best' if improved else ''} | {row['seconds']:.0f}s")
        with (run_dir / "history.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            w.writeheader()
            w.writerows(history)
        if waited >= args.patience:
            print(f"no better score for {args.patience} epochs: stopping early")
            break

    config.update(best_epoch=best_epoch, best_val_macro_f1=round(best, 5),
                  best_val=history[best_epoch - 1] if best_epoch else None,
                  epochs_run=len(history), minutes=round((time.time() - start) / 60, 1))
    (run_dir / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    plot_curves(history, best_epoch, run_dir / "curves.png", f"{args.model}, {stage_dir}, seed {args.seed}")
    print(f"best epoch {best_epoch}: score ({config['best_epoch_chosen_by']}) {best:.4f} | {config['minutes']} min | saved to {run_dir}")


if __name__ == "__main__":
    main()
