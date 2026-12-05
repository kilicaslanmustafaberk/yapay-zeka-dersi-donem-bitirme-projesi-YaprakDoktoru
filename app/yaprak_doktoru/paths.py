"""Where the app's own files are.

From source the files are next to this package (app/models, app/info).
Inside the PyInstaller .exe they are unpacked to a private folder (sys._MEIPASS).
Only these fixed folders are read; the app never writes files.
"""

import sys
from pathlib import Path


def resource_root() -> Path:
    bundle = getattr(sys, "_MEIPASS", None)
    if bundle:  # running from the .exe
        return Path(bundle)
    return Path(__file__).resolve().parent.parent


MODELS_DIR = resource_root() / "models"
INFO_DIR = resource_root() / "info"
MANIFEST = MODELS_DIR / "models.json"
ICON = resource_root() / "assets" / "icon.ico"
