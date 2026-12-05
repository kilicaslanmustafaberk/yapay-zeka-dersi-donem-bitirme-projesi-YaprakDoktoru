"""Yaprak Doktoru - leaf photo -> likely plant disease (desktop app).

Package layout (each part can be changed or replaced on its own):
    paths.py         where the bundled files are (works from source and from the .exe)
    image_guard.py   every photo is checked here before anything else touches it
    model_store.py   reads the model list, checks each model file's SHA-256, opens it
    predictor.py     photo -> probabilities -> result (ONNX Runtime, CPU only)
    i18n.py          interface language (Turkish / English) and every interface text
    disease_info.py  names, descriptions and advice per class (app/info/*.csv)
    ui/              the window (PySide6); knows nothing about ONNX or files
"""

__version__ = "1.1.0"
APP_NAME = "Yaprak Doktoru"
