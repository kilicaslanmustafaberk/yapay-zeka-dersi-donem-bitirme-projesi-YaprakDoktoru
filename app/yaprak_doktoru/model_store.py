"""The list of models (models.json) and safe opening of the model files.

A model file is opened only if:
  * its name in models.json is a plain file name (no folders, no "..")
  * it is not larger than MAX_MODEL_BYTES
  * its SHA-256 fingerprint equals the one written in models.json when the model
    was exported (scripts/export_onnx.py). A changed or damaged file is refused.
The bytes that were checked are the bytes given to ONNX Runtime (the file is
not opened a second time), so the file cannot be swapped after the check.
ONNX Runtime runs only on the CPU; no custom operators are registered.
"""

import hashlib
import hmac
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

from .paths import MANIFEST, MODELS_DIR

MAX_MODEL_BYTES = 64 * 1024 * 1024
MAX_MANIFEST_BYTES = 256 * 1024


class ModelError(Exception):
    """A model cannot be used; str(e) is a message for the user."""


@dataclass(frozen=True)
class ModelInfo:
    key: str
    title: str
    file: str
    sha256: str
    threshold: float
    default: bool
    bytes: int


@dataclass(frozen=True)
class Catalog:
    classes: list[str]
    image_size: int
    models: dict[str, ModelInfo]

    @property
    def default_key(self) -> str:
        return next((k for k, m in self.models.items() if m.default), next(iter(self.models)))


def read_catalog(path: Path = MANIFEST) -> Catalog:
    try:
        if path.stat().st_size > MAX_MANIFEST_BYTES:
            raise ModelError("Model listesi beklenenden büyük.")
        raw = json.loads(path.read_text(encoding="utf-8"))
        classes = [str(c) for c in raw["classes"]]
        shape = raw["input"]["shape"]
        models = {}
        for key, m in raw["models"].items():
            name = str(m["file"])
            if Path(name).name != name or name in ("", ".", "..") or not name.endswith(".onnx"):
                raise ModelError("Model listesinde geçersiz dosya adı var.")
            digest = str(m["sha256"]).lower()
            if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ModelError("Model listesinde geçersiz parmak izi var.")
            threshold = float(m["threshold"])
            if not 0.0 <= threshold <= 1.0:
                raise ModelError("Model listesinde geçersiz eşik değeri var.")
            models[str(key)] = ModelInfo(key=str(key), title=str(m["title"]), file=name, sha256=digest,
                                         threshold=threshold, default=bool(m.get("default")),
                                         bytes=int(m["bytes"]))
        if not models or len(classes) < 2 or shape[1] != shape[2]:
            raise ModelError("Model listesi eksik.")
        return Catalog(classes=classes, image_size=int(shape[1]), models=models)
    except ModelError:
        raise
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        raise ModelError("Model listesi okunamadı. Uygulamayı yeniden kurun.") from None


def _threads() -> int:
    # leave cores for the window; at most 4 (more brings little for one photo)
    return max(1, min(4, (os.cpu_count() or 2) // 2))


def _missing_hint() -> str:
    """What to do when a model file is missing: the .exe carries its models inside,
    a copy run from source needs them downloaded (they are not in the Git repository)."""
    if getattr(sys, "frozen", False):
        return "Uygulamayı yeniden indirin."
    return ("Model dosyalarını projenin GitHub Releases sayfasından indirip "
            "app/models klasörüne koyun (bkz. README).")


def open_session(info: ModelInfo, catalog: Catalog):
    """Check the model file and open it with ONNX Runtime (CPU)."""
    import onnxruntime as ort  # imported here: the window opens before this heavy import

    path = MODELS_DIR / info.file
    try:
        if path.stat().st_size > MAX_MODEL_BYTES:
            raise ModelError(f"{info.title} model dosyası beklenenden büyük.")
        data = path.read_bytes()
    except OSError:
        raise ModelError(f"{info.title} model dosyası bulunamadı. {_missing_hint()}") from None
    if not hmac.compare_digest(hashlib.sha256(data).hexdigest(), info.sha256):
        raise ModelError(f"{info.title} model dosyası değiştirilmiş ya da bozuk; güvenlik için açılmadı.")

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.intra_op_num_threads = _threads()
    so.inter_op_num_threads = 1
    so.log_severity_level = 3  # errors only, nothing written to disk
    try:
        session = ort.InferenceSession(data, sess_options=so, providers=["CPUExecutionProvider"])
    except Exception:
        raise ModelError(f"{info.title} modeli açılamadı.") from None

    inp, out = session.get_inputs()[0], session.get_outputs()[0]
    size = catalog.image_size
    if inp.name != "image" or inp.type != "tensor(uint8)" or list(inp.shape) != [1, size, size, 3] \
            or out.shape[-1] != len(catalog.classes):
        raise ModelError(f"{info.title} modeli beklenen biçimde değil.")
    return session
