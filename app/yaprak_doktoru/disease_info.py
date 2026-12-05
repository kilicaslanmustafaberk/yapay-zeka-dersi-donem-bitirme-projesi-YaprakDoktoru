"""Names, descriptions and general advice per class (app/info/*.csv).

disease_info.csv is the Turkish table written and checked by the team (step 6).
disease_info_en.csv is its English translation: same classes, same meaning; Latin
names are unchanged and the sources are taken from the Turkish table. The app only
reads the tables. Every text is shown as plain text (never as HTML), see
ui/main_window.py.
"""

import csv
import re
from dataclasses import dataclass, replace

from . import i18n
from .paths import INFO_DIR

# sources used only for the Turkish disease names (not for the text): not listed in the app
NAME_ONLY_SOURCES = {"K20"}
ENGLISH_FIELDS = ("plant", "name", "scientific", "cause", "description", "advice")


@dataclass(frozen=True)
class Disease:
    class_name: str
    plant: str
    name: str
    scientific: str
    cause: str
    description: str
    advice: str
    sources: list[str]     # "Institution: title, year" lines
    healthy: bool


def _empty(value: str) -> str:
    return "" if value in ("", "-") else value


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


def _english(table: dict[str, Disease]) -> dict[str, Disease]:
    with (INFO_DIR / "disease_info_en.csv").open(encoding="utf-8", newline="") as f:
        rows = {r["class"]: r for r in csv.DictReader(f)}
    missing = [c for c in table if c not in rows]
    if missing:
        raise ValueError(f"disease_info_en.csv is missing {len(missing)} classes")
    return {c: replace(d, **{k: _empty(rows[c][k]) if k in ("scientific", "cause") else rows[c][k]
                             for k in ENGLISH_FIELDS})
            for c, d in table.items()}


def load_diseases(classes: list[str], language: str | None = None) -> dict[str, Disease]:
    """The table for `language` (default: the interface language)."""
    sources = _source_lines()
    with (INFO_DIR / "disease_info.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    table = {}
    for r in rows:
        refs = [sources[k] for k in r["kaynaklar"].split(";") if k in sources]
        table[r["class"]] = Disease(
            class_name=r["class"], plant=r["bitki"], name=r["tr_ad"],
            scientific=_empty(r["bilimsel_ad"]), cause=_empty(r["etken"]),
            description=r["aciklama"], advice=r["oneri"], sources=refs,
            healthy=r["class"].endswith("healthy"))
    missing = [c for c in classes if c not in table]
    if missing:
        raise ValueError(f"disease_info.csv is missing {len(missing)} classes")
    if (language or i18n.language()) == "en":
        table = _english(table)
    return table


def plants(table: dict[str, Disease]) -> list[str]:
    seen = []
    for d in table.values():
        if d.plant not in seen:
            seen.append(d.plant)
    return seen
