"""Step 1.2 - get to know the PlantVillage data used in this project.

Outputs (all written to results/):
    data/class_counts.csv        images per class, crop, project stage (A/B)
    data/image_properties.csv    image size / colour mode / file type counts
    figures/class_counts.png     bar chart of images per class
    figures/sample_images.png    one random example image per class

Usage:
    .venv\\Scripts\\python.exe scripts\\explore_dataset.py
"""

import csv
import random
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files, no window
import matplotlib.pyplot as plt
from PIL import Image

SEED = 42
PROJECT_ROOT = Path(__file__).resolve().parent.parent
COLOR_DIR = PROJECT_ROOT / "data" / "PlantVillage-Dataset" / "raw" / "color"
RESULTS = PROJECT_ROOT / "results"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

# Crop order, colours (validated colour-blind-safe palette) and project stage.
CROPS = [
    # folder prefix, display name, colour, stage
    ("Tomato", "Tomato", "#257de0", "A"),
    ("Potato", "Potato", "#f47230", "A"),
    ("Pepper,_bell", "Bell pepper", "#00b894", "A"),
    ("Apple", "Apple", "#f2a600", "B"),
    ("Grape", "Grape", "#ee7fac", "B"),
    ("Corn_(maize)", "Corn", "#008a17", "B"),
]

INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e7e7e7"
BASELINE = "#c2c2c2"


def crop_of(class_name: str):
    prefix = class_name.split("___")[0]
    for folder_prefix, display, colour, stage in CROPS:
        if prefix == folder_prefix:
            return display, colour, stage
    raise ValueError(f"Unknown crop in class {class_name!r}")


def disease_of(class_name: str) -> str:
    """'Tomato___Tomato_Yellow_Leaf_Curl_Virus' -> 'Yellow leaf curl virus'."""
    disease = class_name.split("___")[1]
    disease = disease.replace("Tomato_", "").replace("_", " ").strip()
    return disease[0].upper() + disease[1:]


def list_images(class_dir: Path) -> list[Path]:
    return sorted(p for p in class_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)


def collect() -> list[dict]:
    rows = []
    for class_dir in sorted(p for p in COLOR_DIR.iterdir() if p.is_dir()):
        crop, colour, stage = crop_of(class_dir.name)
        rows.append({
            "class": class_dir.name,
            "crop": crop,
            "disease": disease_of(class_dir.name),
            "stage": stage,
            "colour": colour,
            "images": list_images(class_dir),
        })
    crop_order = [c[1] for c in CROPS]
    rows.sort(key=lambda r: (crop_order.index(r["crop"]), -len(r["images"])))
    return rows


def save_class_counts(rows: list[dict]) -> None:
    path = RESULTS / "tables" / "class_counts.csv"
    stage_a_total = sum(len(r["images"]) for r in rows if r["stage"] == "A")
    total = sum(len(r["images"]) for r in rows)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["class", "crop", "disease", "stage", "images",
                    "share_of_stage_A_percent", "share_of_all_27_percent"])
        for r in rows:
            n = len(r["images"])
            share_a = f"{100 * n / stage_a_total:.2f}" if r["stage"] == "A" else ""
            w.writerow([r["class"], r["crop"], r["disease"], r["stage"], n,
                        share_a, f"{100 * n / total:.2f}"])
    print(f"saved {path.relative_to(PROJECT_ROOT)}")


def save_image_properties(rows: list[dict]) -> None:
    sizes, modes, exts = Counter(), Counter(), Counter()
    unreadable = []
    for r in rows:
        for p in r["images"]:
            exts[p.suffix] += 1
            try:
                with Image.open(p) as im:  # reads only the header, fast
                    sizes[f"{im.width}x{im.height}"] += 1
                    modes[im.mode] += 1
            except Exception as e:  # noqa: BLE001 - report every failure
                unreadable.append((p.name, type(e).__name__))
    path = RESULTS / "tables" / "image_properties.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["property", "value", "count"])
        for name, counter in (("size", sizes), ("mode", modes), ("extension", exts)):
            for value, count in counter.most_common():
                w.writerow([name, value, count])
        w.writerow(["unreadable_header", "", len(unreadable)])
    print(f"saved {path.relative_to(PROJECT_ROOT)}")
    print("  sizes     :", dict(sizes.most_common(5)))
    print("  modes     :", dict(modes))
    print("  extensions:", dict(exts))
    print("  unreadable:", len(unreadable), unreadable[:5])


def plot_class_counts(rows: list[dict]) -> None:
    fig, ax = plt.subplots(figsize=(8, 9.5))
    labels = [f"{r['crop']} · {r['disease']}" for r in rows]
    counts = [len(r["images"]) for r in rows]
    y = list(range(len(rows)))[::-1]  # first row at the top

    ax.barh(y, counts, height=0.62, color=[r["colour"] for r in rows],
            edgecolor="white", linewidth=1.0, zorder=2)
    for yi, n in zip(y, counts):
        ax.text(n + 60, yi, f"{n:,}".replace(",", "."), va="center",
                fontsize=8, color=INK)

    ax.set_yticks(y, labels, fontsize=8.5, color=INK)
    ax.set_xlabel("Number of images", fontsize=9, color=INK_SECONDARY)
    ax.set_xlim(0, max(counts) * 1.12)
    ax.xaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda v, _: f"{int(v):,}".replace(",", ".")))
    ax.tick_params(axis="x", labelsize=8, colors=INK_SECONDARY)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(BASELINE)

    # Line between stage A (first 15 classes) and stage B classes.
    n_a = sum(1 for r in rows if r["stage"] == "A")
    boundary = y[n_a - 1] - 0.5
    ax.axhline(boundary, color=INK_SECONDARY, linewidth=0.8, linestyle=(0, (4, 3)))
    ax.text(max(counts) * 1.11, boundary + 0.25, "Stage A (15 classes)", ha="right",
            va="bottom", fontsize=8, color=INK_SECONDARY)
    ax.text(max(counts) * 1.11, boundary - 0.25, "Stage B adds 12 classes", ha="right",
            va="top", fontsize=8, color=INK_SECONDARY)

    handles = [plt.Rectangle((0, 0), 1, 1, color=c[2]) for c in CROPS]
    ax.legend(handles, [c[1] for c in CROPS], loc="lower right", fontsize=8,
              frameon=False, title="Crop", title_fontsize=8.5)
    total = f"{sum(counts):,}".replace(",", ".")
    fig.suptitle("PlantVillage colour images per class", fontsize=11, color=INK,
                 x=0.01, ha="left")
    ax.set_title(f"{len(rows)} classes, {total} images", fontsize=9,
                 color=INK_SECONDARY, loc="left", pad=10)
    fig.tight_layout()
    path = RESULTS / "figures" / "class_counts.png"
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    print(f"saved {path.relative_to(PROJECT_ROOT)}")


def plot_samples(rows: list[dict]) -> None:
    rng = random.Random(SEED)
    n_cols = 10
    n_rows = -(-len(rows) // n_cols)  # ceiling division -> 3 rows for 27 classes
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 1.6, n_rows * 2.0))
    for k, ax in enumerate(axes.flat):
        ax.axis("off")
        if k >= len(rows):
            continue
        r = rows[k]
        with Image.open(rng.choice(r["images"])) as im:
            ax.imshow(im.convert("RGB"))
        disease = r["disease"] if len(r["disease"]) <= 22 else r["disease"][:20] + "…"
        ax.set_title(f"{r['crop']}\n{disease}", fontsize=7, color=INK, pad=3,
                     linespacing=1.3)
    fig.suptitle(f"One random example image per class (27 classes, seed {SEED})",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    path = RESULTS / "figures" / "sample_images.png"
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
    print(f"saved {path.relative_to(PROJECT_ROOT)}")


def main() -> None:
    (RESULTS / "tables").mkdir(parents=True, exist_ok=True)
    (RESULTS / "figures").mkdir(parents=True, exist_ok=True)
    rows = collect()
    print(f"{len(rows)} classes, {sum(len(r['images']) for r in rows)} images")
    save_class_counts(rows)
    save_image_properties(rows)
    plot_class_counts(rows)
    plot_samples(rows)


if __name__ == "__main__":
    main()
