"""Shared helpers for the PlantVillage data: paths, class lists and leaf ids."""

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "data" / "PlantVillage-Dataset"
COLOR_DIR = DATASET_DIR / "raw" / "color"
SEGMENTED_DIR = DATASET_DIR / "raw" / "segmented"  # same leaves, background removed (black)
LEAF_MAP_PATH = DATASET_DIR / "leaf_grouping" / "leaf-map.json"
RESULTS_DIR = PROJECT_ROOT / "results"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

STAGE_A_CROPS = ("Tomato", "Potato", "Pepper,_bell")
STAGE_B_CROPS = STAGE_A_CROPS + ("Apple", "Grape", "Corn_(maize)")


def class_names(crops=STAGE_B_CROPS) -> list[str]:
    """Class folder names whose crop is in `crops`, sorted alphabetically."""
    return sorted(p.name for p in COLOR_DIR.iterdir()
                  if p.is_dir() and p.name.split("___")[0] in crops)


def list_images(class_name: str) -> list[Path]:
    folder = COLOR_DIR / class_name
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)


def load_leaf_map() -> dict:
    with LEAF_MAP_PATH.open(encoding="utf-8") as f:
        return json.load(f)


def leaf_id(class_name: str, file_name: str, leaf_map: dict) -> str | None:
    """Physical-leaf id of an image, or None if the official leaf map does not know it.

    Same matching rule as the official Hugging Face loader (plant_village.py in
    the dataset repository): the part after '___', without ' copy' and the file
    extension, lower-cased, is looked up in leaf-map.json.
    """
    ident = file_name.replace("_final_masked", "")
    if "___" in ident:
        ident = ident.split("___")[-1]
    ident = ident.split("copy")[0]
    for ext in (".jpg", ".JPG", ".jpeg", ".JPEG", ".png", ".PNG"):
        ident = ident.replace(ext, "")
    key = ident.strip().lower()
    suggestions = leaf_map.get(key)
    if not suggestions:
        return None
    if len(suggestions) == 1:
        return suggestions[0]
    for s in suggestions:
        if class_name in s:
            return s
    return None


def _photo_key(file_name: str) -> str:
    """The part of a PlantVillage file name after '___' (if any), without
    '_final_masked' and the extension: 'abc___RS_Late.B 4946.JPG' -> 'RS_Late.B 4946'."""
    name = Path(file_name).stem.replace("_final_masked", "")
    return name.split("___")[-1]


def segmented_paths(class_name: str) -> dict[str, Path]:
    """Colour file name -> its segmented (background removed) file, for one class.

    The segmented file is the colour file's name without extension + '_final_masked.jpg'.
    Only Corn common rust colour files lack the 'abc___' start; they are matched by the
    part after '___', which is unique in that class. (Matching every class only by that
    part would be wrong: in 3 classes up to 8 different photos share it.)
    Colour photos without a segmented version are left out."""
    files = list((SEGMENTED_DIR / class_name).iterdir())
    by_stem = {p.stem.replace("_final_masked", ""): p for p in files}
    by_key = {}
    for p in files:
        by_key.setdefault(_photo_key(p.name), []).append(p)
    out = {}
    for p in list_images(class_name):
        if p.stem in by_stem:
            out[p.name] = by_stem[p.stem]
        elif "___" not in p.stem and len(by_key.get(p.stem, [])) == 1:
            out[p.name] = by_key[p.stem][0]
    return out
