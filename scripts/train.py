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
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.data import (AUGMENT_LEVELS, LeafDataset, eval_transform, read_classes,  # noqa: E402
                      read_split, train_transform)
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
    return p.parse_args()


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


def class_weights(labels: list[int], num_classes: int) -> torch.Tensor:
    """weight = total / (number of classes x photos of the class): a class with
    few photos gets a big weight; if all classes were equal every weight is 1."""
    counts = np.bincount(labels, minlength=num_classes)
    return torch.tensor(len(labels) / (num_classes * counts), dtype=torch.float32)


def macro_f1(confusion: np.ndarray) -> float:
    """Average of the F1 scores of all classes (every class counts the same)."""
    tp = np.diag(confusion).astype(float)
    precision = np.divide(tp, confusion.sum(0), out=np.zeros_like(tp), where=confusion.sum(0) > 0)
    recall = np.divide(tp, confusion.sum(1), out=np.zeros_like(tp), where=confusion.sum(1) > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros_like(tp), where=(precision + recall) > 0)
    return float(f1.mean())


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
    train_samples, val_samples = read_split(args.stage, "train"), read_split(args.stage, "val")
    if args.limit:  # quick test: a random but repeatable part of each set
        rng = random.Random(args.seed)
        train_samples = rng.sample(train_samples, min(args.limit, len(train_samples)))
        val_samples = rng.sample(val_samples, min(args.limit, len(val_samples)))

    loader_args = dict(batch_size=args.batch_size, num_workers=args.workers, pin_memory=True,
                       persistent_workers=args.workers > 0, worker_init_fn=seed_worker)
    train_loader = DataLoader(LeafDataset(train_samples, train_transform(args.augment)), shuffle=True,
                              drop_last=True, generator=torch.Generator().manual_seed(args.seed), **loader_args)
    val_loader = DataLoader(LeafDataset(val_samples, eval_transform()), shuffle=False, **loader_args)

    model = build_model(args.model, len(classes), pretrained=args.pretrained).to(device)
    weights = class_weights([lab for _, lab in train_samples], len(classes))
    criterion = torch.nn.CrossEntropyLoss(weight=weights.to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = args.epochs * len(train_loader)
    warmup_steps = max(1, int(args.warmup_epochs * len(train_loader)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: lr_factor(s, warmup_steps, total_steps))
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    name = f"{args.model}_seed{args.seed}"
    run_dir = args.runs_dir / f"stage_{args.stage}" / name
    ckpt_dir = args.checkpoints_dir / f"stage_{args.stage}" / name
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(classes=classes, train_images=len(train_samples), val_images=len(val_samples),
                  class_weights=[round(w, 4) for w in weights.tolist()],
                  parameters=sum(p.numel() for p in model.parameters()),
                  device=torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
                  torch=torch.__version__, python=sys.version.split()[0])
    print(f"{name} | stage {args.stage} | {len(classes)} classes | train {len(train_samples)} "
          f"val {len(val_samples)} | {config['parameters']:,} parameters | {config['device']}")

    history, best, best_epoch, waited, start = [], -1.0, 0, 0, time.time()
    for epoch in range(1, args.epochs + 1):
        t = time.time()
        tr = run_epoch(model, train_loader, criterion, device, len(classes), optimizer, scheduler, scaler)
        va = run_epoch(model, val_loader, criterion, device, len(classes))
        row = {"epoch": epoch, "lr": round(optimizer.param_groups[0]["lr"], 8),
               **{f"train_{k}": round(v, 5) for k, v in tr.items()},
               **{f"val_{k}": round(v, 5) for k, v in va.items()},
               "seconds": round(time.time() - t, 1)}
        history.append(row)
        improved = va["macro_f1"] > best
        if improved:
            best, best_epoch, waited = va["macro_f1"], epoch, 0
            torch.save({"model": args.model, "stage": args.stage, "classes": classes, "epoch": epoch,
                        "val": va, "state_dict": model.state_dict()}, ckpt_dir / "best.pt")
        else:
            waited += 1
        print(f"epoch {epoch:2d} | train loss {tr['loss']:.4f} acc {tr['accuracy']:.4f} | "
              f"val loss {va['loss']:.4f} acc {va['accuracy']:.4f} macro F1 {va['macro_f1']:.4f}"
              f"{'  * best' if improved else ''} | {row['seconds']:.0f}s")
        with (run_dir / "history.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            w.writeheader()
            w.writerows(history)
        if waited >= args.patience:
            print(f"no better macro F1 for {args.patience} epochs: stopping early")
            break

    config.update(best_epoch=best_epoch, best_val_macro_f1=round(best, 5),
                  epochs_run=len(history), minutes=round((time.time() - start) / 60, 1))
    (run_dir / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    plot_curves(history, best_epoch, run_dir / "curves.png", f"{args.model}, stage {args.stage}, seed {args.seed}")
    print(f"best epoch {best_epoch}: validation macro F1 {best:.4f} | {config['minutes']} min | saved to {run_dir}")


if __name__ == "__main__":
    main()
