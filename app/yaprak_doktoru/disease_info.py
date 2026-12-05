"""Turkish names, descriptions and general advice per class (app/info/*.csv).

The tables are written by the team (step 6); the app only reads them. Every text
is shown as plain text (never as HTML), see ui/main_window.py.
"""

import csv
import re
from dataclasses import dataclass

from .paths import INFO_DIR

WARNING = "Bu sonuç tahmindir, kesin teşhis için ziraat mühendisine danışın."
# sources used only for the Turkish disease names (not for the text): not listed in the app
NAME_ONLY_SOURCES = {"K20"}


@dataclass(frozen=True)
class Disease:
    class_name: str
    plant: str
    name: str
    scientific: str
    cause: str
    description: str
    advice: str
    sources: list[str]     # "Kurum: başlık (yıl)" lines
    healthy: bool


def _source_lines() -> dict[str, str]:
    with (INFO_DIR / "disease_sources.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    out = {}
    for r in rows:
        if r["id"] in NAME_ONLY_SOURCES:
            continue
        year = re.search(r"(19|20)\d\d", r["tarih"])  # "Gözden geçirme 2021", "2024-01-10", "12/2013"
        out[r["id"]] = f"{r['kurum']}: {r['baslik']}" + (f", {year.group(0)}" if year else "")
    return out


def load_diseases(classes: list[str]) -> dict[str, Disease]:
    sources = _source_lines()
    with (INFO_DIR / "disease_info.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    table = {}
    for r in rows:
        refs = [sources[k] for k in r["kaynaklar"].split(";") if k in sources]
        table[r["class"]] = Disease(
            class_name=r["class"], plant=r["bitki"], name=r["tr_ad"],
            scientific="" if r["bilimsel_ad"] in ("", "-") else r["bilimsel_ad"],
            cause="" if r["etken"] in ("", "-") else r["etken"],
            description=r["aciklama"], advice=r["oneri"], sources=refs,
            healthy=r["class"].endswith("healthy"))
    missing = [c for c in classes if c not in table]
    if missing:
        raise ValueError(f"disease_info.csv is missing {len(missing)} classes")
    return table


def plants(table: dict[str, Disease]) -> list[str]:
    seen = []
    for d in table.values():
        if d.plant not in seen:
            seen.append(d.plant)
    return seen
