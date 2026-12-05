"""Security tests: crafted and broken files must be refused safely.

Run (app environment, from the app folder):
    ..\\.venv-app\\Scripts\\python.exe -m unittest discover -s tests -v
"""

import hashlib
import io
import json
import shutil
import struct
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from yaprak_doktoru import image_guard as g  # noqa: E402
from yaprak_doktoru import model_store as ms  # noqa: E402


def png_with_header(width: int, height: int) -> bytes:
    """A tiny PNG file that CLAIMS a huge size (decompression bomb header)."""
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(b"\x00" * 10)) + chunk(b"IEND", b"")


class ImageGuardTests(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def write(self, name: str, data: bytes) -> Path:
        p = self.dir / name
        p.write_bytes(data)
        return p

    def save(self, name: str, im: Image.Image, fmt: str, **kw) -> Path:
        buf = io.BytesIO()
        im.save(buf, fmt, **kw)
        return self.write(name, buf.getvalue())

    def rejected(self, path):
        with self.assertRaises(g.ImageRejected) as ctx:
            g.load_checked(path)
        return str(ctx.exception)

    # --- accepted ---
    def test_normal_photos_are_accepted(self):
        im = Image.new("RGB", (300, 200), (40, 120, 60))
        for name, fmt in (("a.jpg", "JPEG"), ("b.png", "PNG"), ("c.webp", "WEBP"), ("d.bmp", "BMP")):
            out = g.load_checked(self.save(name, im, fmt))
            self.assertEqual(out.image.mode, "RGB")
            self.assertEqual(out.image.size, (300, 200))

    def test_transparent_png_becomes_rgb(self):
        out = g.load_checked(self.save("t.png", Image.new("RGBA", (64, 64), (0, 0, 0, 0)), "PNG"))
        self.assertEqual(out.image.mode, "RGB")
        self.assertEqual(out.image.getpixel((0, 0)), (255, 255, 255))

    def test_big_jpeg_is_decoded_at_reduced_scale(self):
        out = g.load_checked(self.save("big.jpg", Image.new("RGB", (4000, 3000)), "JPEG"))
        self.assertLessEqual(max(out.image.size), 2000)

    # --- refused ---
    def test_wrong_extension(self):
        self.rejected(self.write("x.gif", b"GIF89a" + b"\x00" * 100))
        self.rejected(self.write("x.exe", b"MZ" + b"\x00" * 100))
        self.rejected(self.write("x.svg", b"<svg xmlns='http://www.w3.org/2000/svg'/>" * 3))

    def test_content_does_not_match_extension(self):
        png = self.save("p.png", Image.new("RGB", (64, 64)), "PNG").read_bytes()
        self.rejected(self.write("fake.jpg", png))
        self.rejected(self.write("script.jpg", b"#!/bin/sh\necho hi\n" * 10))
        self.rejected(self.write("program.png", b"MZ\x90\x00" + b"\x00" * 200))

    def test_empty_and_truncated(self):
        self.rejected(self.write("empty.jpg", b""))
        jpg = self.save("ok.jpg", Image.new("RGB", (200, 200), (10, 200, 30)), "JPEG").read_bytes()
        self.rejected(self.write("cut.jpg", jpg[:200]))

    def test_decompression_bomb_header(self):
        self.rejected(self.write("bomb.png", png_with_header(100_000, 100_000)))
        self.rejected(self.write("wide.png", png_with_header(20_000, 40)))

    def test_too_many_pixels_with_small_sides(self):
        # 7.500 x 7.000 = 52,5 megapixels: each side allowed, the total is not
        self.rejected(self.save("mp.png", Image.new("1", (7500, 7000)), "PNG"))

    def test_too_small(self):
        self.rejected(self.save("tiny.png", Image.new("RGB", (8, 8)), "PNG"))

    def test_too_large_file(self):
        p = self.dir / "huge.jpg"
        with p.open("wb") as f:
            f.write(b"\xff\xd8\xff\xe0")
            f.truncate(g.MAX_BYTES + 1)
        self.rejected(p)

    def test_not_a_file_and_missing(self):
        d = self.dir / "folder.jpg"
        d.mkdir()
        self.rejected(d)
        self.rejected(self.dir / "missing.jpg")

    def test_network_and_device_paths(self):
        for p in (r"\\server\share\leaf.jpg", r"\\?\C:\leaf.jpg", r"\\.\PhysicalDrive0", "//server/share/a.jpg"):
            self.assertIn("Ağ", self.rejected(p))

    def test_message_never_contains_the_path(self):
        p = self.write("secret_folder_name.jpg", b"not a picture at all" * 10)
        self.assertNotIn("secret_folder_name", self.rejected(p))


class ModelStoreTests(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.model = self.dir / "m.onnx"
        self.model.write_bytes(b"not really a model")
        self.digest = hashlib.sha256(self.model.read_bytes()).hexdigest()

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def manifest(self, **model) -> Path:
        m = {"title": "T", "file": "m.onnx", "sha256": self.digest, "threshold": 0.9, "bytes": 18, "default": True}
        m.update(model)
        p = self.dir / "models.json"
        p.write_text(json.dumps({"classes": ["a", "b"], "input": {"shape": [1, 224, 224, 3]},
                                 "models": {"m": m}}), encoding="utf-8")
        return p

    def test_path_traversal_in_file_name(self):
        for bad in ("../m.onnx", "..\\m.onnx", "C:\\Windows\\m.onnx", "sub/m.onnx", "m.dll"):
            with self.assertRaises(ms.ModelError):
                ms.read_catalog(self.manifest(file=bad))

    def test_bad_fingerprint_and_threshold(self):
        with self.assertRaises(ms.ModelError):
            ms.read_catalog(self.manifest(sha256="xyz"))
        with self.assertRaises(ms.ModelError):
            ms.read_catalog(self.manifest(threshold=1.5))

    def test_changed_model_file_is_refused(self):
        catalog = ms.read_catalog(self.manifest())
        old = ms.MODELS_DIR
        ms.MODELS_DIR = self.dir
        try:
            self.model.write_bytes(b"tampered model bytes")
            with self.assertRaises(ms.ModelError) as ctx:
                ms.open_session(catalog.models["m"], catalog)
            self.assertIn("değiştirilmiş", str(ctx.exception))
        finally:
            ms.MODELS_DIR = old

    def test_real_models_match_their_fingerprints(self):
        catalog = ms.read_catalog()
        for info in catalog.models.values():
            data = (ms.MODELS_DIR / info.file).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), info.sha256, info.file)


class NoNetworkTest(unittest.TestCase):
    def test_app_code_has_no_network_modules(self):
        import re
        banned = [r"\bsocket\b", r"\burllib\b", r"http\.client", r"\brequests\b", r"QtNetwork", r"QNetwork",
                  r"\bwebbrowser\b", r"QDesktopServices", r"\bsubprocess\b", r"os\.system", r"\bpickle\b",
                  r"(?<![.\w])eval\(", r"(?<![.\w])exec\("]  # Python's eval/exec, not Qt's dialog.exec()
        root = Path(__file__).resolve().parent.parent
        for f in list((root / "yaprak_doktoru").rglob("*.py")) + [root / "main.py"]:
            text = f.read_text(encoding="utf-8")
            for pattern in banned:
                self.assertIsNone(re.search(pattern, text), f"{f.name} uses {pattern}")


if __name__ == "__main__":
    unittest.main()
