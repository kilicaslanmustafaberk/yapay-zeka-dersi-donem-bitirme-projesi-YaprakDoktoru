"""Photo -> result. No window code here, so it can be tested and reused alone."""

import time
from dataclasses import dataclass

import numpy as np
from PIL import Image

from .model_store import Catalog, ModelInfo, open_session


@dataclass(frozen=True)
class Guess:
    label: int
    class_name: str
    probability: float


@dataclass(frozen=True)
class Result:
    model_key: str
    recognised: bool          # False -> show "tanıyamadım" instead of a disease
    top: list[Guess]          # best first
    threshold: float
    milliseconds: float


class Predictor:
    """Keeps the opened models; opens a model only the first time it is needed."""

    def __init__(self, catalog: Catalog):
        self.catalog = catalog
        self._sessions: dict[str, object] = {}

    def ensure_loaded(self, key: str) -> None:
        if key not in self._sessions:
            self._sessions[key] = open_session(self.catalog.models[key], self.catalog)

    def predict(self, key: str, image: Image.Image) -> Result:
        info: ModelInfo = self.catalog.models[key]
        self.ensure_loaded(key)
        size = self.catalog.image_size
        start = time.perf_counter()
        # same preparation as the ONNX check in scripts/export_onnx.py
        small = image.resize((size, size), Image.Resampling.BILINEAR)
        x = np.ascontiguousarray(np.asarray(small, dtype=np.uint8)[None])
        probs = self._sessions[key].run(None, {"image": x})[0][0].astype(np.float64)
        ms = (time.perf_counter() - start) * 1000
        if not np.all(np.isfinite(probs)):
            probs = np.zeros_like(probs)
        order = np.argsort(probs)[::-1][:3]
        top = [Guess(int(i), self.catalog.classes[int(i)], float(probs[i])) for i in order]
        return Result(model_key=key, recognised=top[0].probability >= info.threshold,
                      top=top, threshold=info.threshold, milliseconds=ms)
