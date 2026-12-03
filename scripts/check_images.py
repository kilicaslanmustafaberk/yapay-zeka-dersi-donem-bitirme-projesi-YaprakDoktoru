"""Step 1.3 (part 1) - check every image: can it be fully decoded, is it an exact
or near duplicate of another image?

For every image this script records:
    sha256   fingerprint of the file bytes (same value = byte-identical file)
    phash    64-bit perceptual hash (similar pictures -> similar hashes)
    leaf_id  physical-leaf id from the official leaf map (empty if unknown)

Outputs:
    results/tables/image_index.csv        one row per image (inputs for later steps)
    results/tables/exact_duplicates.csv   groups of byte-identical files
    results/tables/near_duplicates.csv    image pairs with phash distance <= MAX_DIST

Usage:
    .venv\\Scripts\\python.exe scripts\\check_images.py
"""

import csv
import hashlib
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.plantvillage import (COLOR_DIR, RESULTS_DIR, class_names, leaf_id,  # noqa: E402
                              list_images, load_leaf_map)

MAX_DIST = 10  # report pairs whose perceptual hashes differ in at most 10 of 64 bits


def dct_matrix(n: int) -> np.ndarray:
    """Matrix of the 1-D DCT-II, so that dct2(x) = C @ x @ C.T."""
    k = np.arange(n)[:, None]
    i = np.arange(n)[None, :]
    c = np.cos(np.pi * (2 * i + 1) * k / (2 * n))
    c[0] *= 1 / np.sqrt(2)
    return c * np.sqrt(2 / n)


DCT32 = dct_matrix(32)


def phash(im: Image.Image) -> int:
    """Perceptual hash: 32x32 grey image -> DCT -> 8x8 lowest frequencies -> 64 bits."""
    grey = np.asarray(im.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float64)
    low = (DCT32 @ grey @ DCT32.T)[:8, :8].flatten()
    median = np.median(low[1:])  # ignore the DC term (overall brightness)
    bits = low > median
    return int("".join("1" if b else "0" for b in bits), 2)


def main() -> None:
    leaf_map = load_leaf_map()
    rows = []
    for cls in class_names():
        for path in list_images(cls):
            data = path.read_bytes()
            row = {
                "class": cls,
                "file": path.name,
                "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
                "leaf_id": leaf_id(cls, path.name, leaf_map) or "",
                "decode_ok": 1,
                "error": "",
                "mode": "",
                "phash": "",
            }
            try:
                with Image.open(path) as im:
                    im.load()  # decode every pixel, not only the header
                    row["mode"] = im.mode
                    row["phash"] = f"{phash(im):016x}"
            except Exception as e:  # noqa: BLE001 - every failure is reported
                row["decode_ok"] = 0
                row["error"] = f"{type(e).__name__}: {e}"
            rows.append(row)
        print(f"{cls}: {len(list_images(cls))} images checked")

    out = RESULTS_DIR / "tables"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "image_index.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # 1) Decode failures.
    bad = [r for r in rows if not r["decode_ok"]]
    print(f"\nImages: {len(rows)} | could not be decoded: {len(bad)}")
    for r in bad:
        print("  BAD:", r["class"], r["file"], r["error"])

    # 2) Exact duplicates (same bytes).
    by_hash = defaultdict(list)
    for r in rows:
        by_hash[r["sha256"]].append(r)
    groups = [g for g in by_hash.values() if len(g) > 1]
    cross = [g for g in groups if len({r["class"] for r in g}) > 1]
    print(f"Exact duplicate groups: {len(groups)} "
          f"({sum(len(g) for g in groups)} files, {len(cross)} groups span 2+ classes)")
    with (out / "exact_duplicates.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["group", "sha256", "class", "file"])
        for gi, g in enumerate(groups):
            for r in g:
                w.writerow([gi, r["sha256"], r["class"], r["file"]])

    # 3) Near duplicates (perceptual hash distance <= MAX_DIST), all pairs.
    ok = [r for r in rows if r["phash"]]
    hashes = np.array([int(r["phash"], 16) for r in ok], dtype=np.uint64)
    pairs = []
    for i in range(len(ok)):
        dist = np.bitwise_count(hashes[i + 1:] ^ hashes[i])
        for j in np.nonzero(dist <= MAX_DIST)[0]:
            pairs.append((i, i + 1 + int(j), int(dist[j])))
    with (out / "near_duplicates.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["distance", "class_a", "file_a", "class_b", "file_b",
                    "same_class", "same_bytes", "same_leaf_id"])
        for i, j, d in pairs:
            a, b = ok[i], ok[j]
            same_leaf = "" if not (a["leaf_id"] and b["leaf_id"]) else int(a["leaf_id"] == b["leaf_id"])
            w.writerow([d, a["class"], a["file"], b["class"], b["file"],
                        int(a["class"] == b["class"]), int(a["sha256"] == b["sha256"]), same_leaf])
    print(f"Near-duplicate pairs (phash distance <= {MAX_DIST}): {len(pairs)}")
    hist = np.bincount([d for _, _, d in pairs], minlength=MAX_DIST + 1)
    print("  pairs per distance:", {d: int(n) for d, n in enumerate(hist)})
    print("  pairs across classes:", sum(1 for i, j, _ in pairs if ok[i]["class"] != ok[j]["class"]))
    print(f"Saved results to {out.relative_to(COLOR_DIR.parents[3])}")


if __name__ == "__main__":
    main()
