"""Step 7.1 - convert the Stage B models to ONNX for the desktop app.

Example:
    .venv\\Scripts\\python.exe -X utf8 scripts\\export_onnx.py

Which models: the seed of each model chosen in step 5.3 (best validation score).
The "not recognised" threshold of each model comes from step 5.4.

What goes into the ONNX file (so the app has as little to get wrong as possible):
    input   "image": uint8, shape (1, 224, 224, 3) - an RGB photo already resized to 224 x 224
    inside  0..255 -> 0..1 -> ImageNet normalisation -> the network -> softmax
    output  "probs": float32, shape (1, 27) - probability of every class

Check: the ONNX model (run by ONNX Runtime on the CPU, photos resized by Pillow as in
the app) must give the same answer as the PyTorch model (photos prepared by
torchvision as in training) on the VALIDATION photos. The agreement and the largest
probability difference are reported. The test photos are not used.

Outputs:
    app/models/<model>.onnx        (not in git: published on GitHub Releases)
    app/models/models.json         list of models: file, SHA-256, classes, threshold, size
    results/eval/stage_B_4B2/onnx_check.csv   agreement of ONNX and PyTorch
"""

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import load_model  # noqa: E402
from src.data import IMAGE_SIZE, MEAN, STD, read_classes, read_real_split, read_split  # noqa: E402
from src.plantvillage import PROJECT_ROOT, RESULTS_DIR  # noqa: E402

STAGE, TAG = "B", "4B2"
# step 5.3 / 5.4 (ozel/kararlar.md): seed with the best validation score and its threshold
APP_MODELS = {
    "efficientnet_b0": {"seed": 43, "threshold": 0.944753, "title": "EfficientNet-B0", "default": True},
    "mobilenet_v2": {"seed": 44, "threshold": 0.867949, "title": "MobileNetV2", "default": False},
    "simple_cnn": {"seed": 43, "threshold": 0.691186, "title": "Basit CNN", "default": False},
}
OPSET = 18


class AppModel(torch.nn.Module):
    """uint8 photo (N, 224, 224, 3) -> class probabilities (N, classes)."""

    def __init__(self, net: torch.nn.Module):
        super().__init__()
        self.net = net
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1) * 255.0)
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1) * 255.0)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        x = image.permute(0, 3, 1, 2).float()
        x = (x - self.mean) / self.std  # same as /255 then Normalize(MEAN, STD)
        return torch.softmax(self.net(x), dim=1)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Convert the Stage B models to ONNX and check them.")
    p.add_argument("--models", nargs="+", default=list(APP_MODELS), choices=list(APP_MODELS))
    p.add_argument("--checkpoints-dir", type=Path, default=PROJECT_ROOT / "checkpoints")
    p.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "app" / "models")
    p.add_argument("--check-photos", type=int, default=0, help="0 = all validation photos")
    return p.parse_args()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def app_input(path: Path) -> np.ndarray:
    """Photo prepared exactly as the app does it (Pillow, bilinear resize)."""
    with Image.open(path) as im:
        im = im.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
        return np.asarray(im, dtype=np.uint8)[None]


@torch.inference_mode()
def torch_probs(net, samples, device) -> np.ndarray:
    """PyTorch probabilities with the training-time preparation (torchvision)."""
    from torch.utils.data import DataLoader
    from src.data import LeafDataset, eval_transform
    loader = DataLoader(LeafDataset(samples, eval_transform()), batch_size=64, num_workers=8)
    return torch.cat([torch.softmax(net(x.to(device)).float(), 1).cpu() for x, _ in loader]).numpy()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    classes = read_classes(STAGE)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    samples = read_split(STAGE, "val") + read_real_split(STAGE, "val", ("plantdoc", "potato"))
    if args.check_photos:
        samples = samples[:: max(1, len(samples) // args.check_photos)][: args.check_photos]
    manifest_path = args.out_dir / "models.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    manifest.update({"format": 1, "classes": classes, "input": {
        "name": "image", "dtype": "uint8", "shape": [1, IMAGE_SIZE, IMAGE_SIZE, 3], "layout": "NHWC RGB",
        "resize": "Pillow BILINEAR to 224x224, whole photo"}, "output": {"name": "probs", "shape": [1, len(classes)]}})
    manifest.setdefault("models", {})
    checks = []

    for name in args.models:
        cfg = APP_MODELS[name]
        net, epoch = load_model(name, f"{STAGE}_{TAG}", cfg["seed"], classes, args.checkpoints_dir, torch.device("cpu"))
        wrapped = AppModel(net.eval()).eval()
        path = args.out_dir / f"{name}.onnx"
        dummy = torch.zeros(1, IMAGE_SIZE, IMAGE_SIZE, 3, dtype=torch.uint8)
        program = torch.onnx.export(wrapped, (dummy,), dynamo=True, opset_version=OPSET,
                                    input_names=["image"], output_names=["probs"], external_data=False)
        program.save(str(path))
        onnx.checker.check_model(str(path), full_check=True)

        # agreement: ONNX Runtime on CPU (app) vs PyTorch (training) on validation photos
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        ref = torch_probs(net.to(device), samples, device)
        t0 = time.perf_counter()
        got = np.concatenate([sess.run(None, {"image": app_input(p)})[0] for p, _ in samples])
        seconds = time.perf_counter() - t0
        y = np.array([lab for _, lab in samples])
        same = (ref.argmax(1) == got.argmax(1))
        row = {"model": name, "seed": cfg["seed"], "photos": len(samples),
               "same_answer": round(float(same.mean()), 5), "different_answers": int((~same).sum()),
               "max_prob_difference": round(float(np.abs(ref - got).max()), 5),
               "accuracy_pytorch": round(float((ref.argmax(1) == y).mean()), 5),
               "accuracy_onnx_app": round(float((got.argmax(1) == y).mean()), 5),
               "ms_per_photo_with_loading": round(1000 * seconds / len(samples), 2)}
        checks.append(row)
        print(" | ".join(f"{k} {v}" for k, v in row.items()))

        manifest["models"][name] = {
            "title": cfg["title"], "file": path.name, "sha256": sha256(path), "bytes": path.stat().st_size,
            "seed": cfg["seed"], "best_epoch": epoch, "threshold": cfg["threshold"], "default": cfg["default"],
            "opset": OPSET, "license": "CC BY-SA 3.0 (trained on PlantVillage)"}
        net.cpu()

    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    out = RESULTS_DIR / "eval" / f"stage_{STAGE}_{TAG}" / "onnx_check.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(checks[0]))
        w.writeheader()
        w.writerows(checks)
    print(f"saved: {manifest_path} and {out}")


if __name__ == "__main__":
    main()
