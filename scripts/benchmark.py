"""Step 4.2 - compare the three models: test success, prediction time and size.

Example:
    .venv\\Scripts\\python.exe scripts\\benchmark.py --stage A

Prediction time is measured the way the desktop app will use the model:
ONE photo at a time, on the CPU (the app will not need a graphics card).
The GPU time (also one photo at a time) is measured only for comparison.

    preprocess   open the photo file, resize to 224x224, normalise
    model        run the model on the prepared photo
Each is repeated on the same set of test photos after a few warm-up runs; the
median (middle value) is reported because it ignores rare slow runs caused by
other programs.

The test results are read from results/eval/stage_<A|B>/summary.csv (step 4.1);
this script does NOT measure accuracy again.

Outputs, results/eval/stage_<A|B>/:
    benchmark.json    timing details, computer and library information
    comparison.csv    one row per model: test accuracy and macro F1, mistakes,
                      parameters, model file size, CPU and GPU time per photo
"""

import argparse
import csv
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.data import eval_transform, read_classes, read_split  # noqa: E402
from src.models import MODEL_NAMES, build_model  # noqa: E402
from src.plantvillage import PROJECT_ROOT, RESULTS_DIR  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Measure prediction time and size of the trained models.")
    p.add_argument("--stage", default="A", choices=("A", "B"))
    p.add_argument("--models", nargs="+", default=list(MODEL_NAMES), choices=MODEL_NAMES)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--photos", type=int, default=100, help="number of test photos to time")
    p.add_argument("--warmup", type=int, default=10, help="untimed runs before measuring")
    p.add_argument("--checkpoints-dir", type=Path, default=PROJECT_ROOT / "checkpoints")
    p.add_argument("--out-dir", type=Path, default=RESULTS_DIR / "eval")
    return p.parse_args()


def median_ms(times: list[float]) -> float:
    return round(statistics.median(times) * 1000, 2)


def time_model(model, photos: list[torch.Tensor], device, warmup: int) -> list[float]:
    """Seconds per photo, batch size 1."""
    model = model.to(device)
    times = []
    with torch.inference_mode():
        for i, x in enumerate(photos[:warmup] + photos):
            x = x.unsqueeze(0).to(device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            model(x)
            if device.type == "cuda":
                torch.cuda.synchronize()  # wait until the graphics card has really finished
            if i >= warmup:
                times.append(time.perf_counter() - start)
    return times


def main() -> None:
    args = parse_args()
    classes = read_classes(args.stage)
    stage_dir = args.out_dir / f"stage_{args.stage}"
    with (stage_dir / "summary.csv").open(encoding="utf-8") as f:
        test = {r["model"]: r for r in csv.DictReader(f) if r["set"] == "test"}

    # The same test photos for every model, spread over the whole test set
    samples = read_split(args.stage, "test")
    step = max(1, len(samples) // args.photos)
    paths = [path for path, _ in samples[::step][:args.photos]]
    transform = eval_transform()

    prep_times, photos = [], []
    for i, path in enumerate(paths[:args.warmup] + paths):
        start = time.perf_counter()
        with Image.open(path) as im:
            x = transform(im.convert("RGB"))
        if i >= args.warmup:
            prep_times.append(time.perf_counter() - start)
            photos.append(x)

    gpu = torch.device("cuda") if torch.cuda.is_available() else None
    info = {"cpu": platform.processor(), "cpu_threads_used": torch.get_num_threads(),
            "gpu": torch.cuda.get_device_name() if gpu else None, "torch": torch.__version__,
            "photos_timed": len(photos), "warmup_runs": args.warmup,
            "preprocess_ms_median": median_ms(prep_times), "models": {}}
    print(f"{len(photos)} test photos | CPU {info['cpu']} ({info['cpu_threads_used']} threads) | "
          f"preprocess {info['preprocess_ms_median']} ms per photo")

    rows = []
    for name in args.models:
        path = args.checkpoints_dir / f"stage_{args.stage}" / f"{name}_seed{args.seed}" / "best.pt"
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        model = build_model(name, len(classes), pretrained=False)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        params = sum(p.numel() for p in model.parameters())
        cpu_ms = median_ms(time_model(model, photos, torch.device("cpu"), args.warmup))
        gpu_ms = median_ms(time_model(model, photos, gpu, args.warmup)) if gpu else None
        t = test.get(name, {})
        row = {"model": name, "test_accuracy": t.get("accuracy"), "test_macro_f1": t.get("macro_f1"),
               "test_mistakes": round((1 - float(t["accuracy"])) * int(t["photos"])) if t else None,
               "parameters": params, "file_mb": round(path.stat().st_size / 1e6, 1),
               "cpu_ms_per_photo": cpu_ms, "cpu_ms_with_preprocess": round(cpu_ms + info["preprocess_ms_median"], 2),
               "gpu_ms_per_photo": gpu_ms}
        rows.append(row)
        info["models"][name] = row
        print(f"{name:16s} | test macro F1 {row['test_macro_f1']} | {params:,} parameters | "
              f"{row['file_mb']} MB | CPU {cpu_ms} ms | GPU {gpu_ms} ms per photo")

    with (stage_dir / "comparison.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (stage_dir / "benchmark.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"saved: {stage_dir / 'comparison.csv'}")


if __name__ == "__main__":
    main()
