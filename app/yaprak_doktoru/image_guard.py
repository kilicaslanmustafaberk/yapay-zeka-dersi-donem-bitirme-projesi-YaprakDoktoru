"""Checks every photo before it is decoded or shown.

A photo file comes from outside, so it is treated as untrusted. In order:
  1. the path must be an ordinary local file (no network share, no device path)
  2. the extension must be one of the allowed photo types
  3. the file size must be between MIN_BYTES and MAX_BYTES
  4. the file is read ONCE into memory; everything after works on those bytes,
     so the file cannot be swapped between the checks and the use
  5. the first bytes (the "magic number") must match the extension's format
  6. Pillow may only use the decoders of the allowed formats
  7. width, height and pixel count are checked BEFORE the pixels are decoded
     (a tiny file can claim to be a giant image: a "decompression bomb")
  8. the file structure is verified, then decoded in a fresh object
Any failure becomes an ImageRejected with a plain Turkish message; the original
error text is never shown (it can contain paths or library details).
"""

import io
import os
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageOps

MAX_BYTES = 25 * 1024 * 1024        # 25 MB: larger than any normal phone photo
MIN_BYTES = 64
MAX_SIDE = 12_000                   # pixels on one side
MAX_PIXELS = 50_000_000             # 50 megapixels
MIN_SIDE = 32

# extension -> formats Pillow may report for it (phones save some JPEGs as "MPO")
ALLOWED = {".jpg": {"JPEG", "MPO"}, ".jpeg": {"JPEG", "MPO"}, ".png": {"PNG"},
           ".webp": {"WEBP"}, ".bmp": {"BMP"}}
DECODERS = sorted({f for fs in ALLOWED.values() for f in fs} - {"MPO"}) + ["MPO"]
FILE_FILTER = "Fotoğraflar (*.jpg *.jpeg *.png *.webp *.bmp)"

# global Pillow limit as a second line of defence (step 7 does the precise check)
Image.MAX_IMAGE_PIXELS = MAX_PIXELS


class ImageRejected(Exception):
    """The photo cannot be used; str(e) is a message for the user."""


@dataclass(frozen=True)
class CheckedImage:
    image: Image.Image     # RGB, upright (EXIF orientation applied), fully decoded
    name: str              # file name only, for display
    format: str
    original_size: tuple[int, int]


def _magic_format(head: bytes) -> str | None:
    if head.startswith(b"\xff\xd8\xff"):
        return "JPEG"
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "PNG"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "WEBP"
    if head.startswith(b"BM"):
        return "BMP"
    return None


def _is_remote_or_device(path: Path) -> bool:
    text = str(path)
    if text.startswith(("\\\\", "//")):  # \\server\share, \\?\ and \\.\ device paths
        return True
    if sys.platform == "win32" and path.drive:
        import ctypes
        DRIVE_REMOTE = 4
        return ctypes.windll.kernel32.GetDriveTypeW(path.drive + "\\") == DRIVE_REMOTE
    return False


def load_checked(path_like: str | os.PathLike) -> CheckedImage:
    path = Path(path_like)
    if _is_remote_or_device(path):
        raise ImageRejected("Ağ klasöründeki dosyalar açılmıyor. Fotoğrafı önce bilgisayara kopyalayın.")
    ext = path.suffix.lower()
    if ext not in ALLOWED:
        raise ImageRejected("Bu dosya türü desteklenmiyor. JPG, PNG, WEBP veya BMP fotoğraf seçin.")
    try:
        st = path.stat()
    except OSError:
        raise ImageRejected("Dosya bulunamadı ya da okunamıyor.") from None
    if not path.is_file():
        raise ImageRejected("Seçilen şey bir dosya değil.")
    if st.st_size > MAX_BYTES:
        raise ImageRejected("Dosya çok büyük (en fazla 25 MB). Daha küçük bir fotoğraf seçin.")
    if st.st_size < MIN_BYTES:
        raise ImageRejected("Dosya boş ya da bozuk.")
    try:
        with path.open("rb") as f:
            data = f.read(MAX_BYTES + 1)
    except OSError:
        raise ImageRejected("Dosya okunamadı.") from None
    if len(data) > MAX_BYTES:  # the file grew after the size check
        raise ImageRejected("Dosya çok büyük (en fazla 25 MB). Daha küçük bir fotoğraf seçin.")

    magic = _magic_format(data[:16])
    allowed = ALLOWED[ext]
    if magic is None or (magic not in allowed and not (magic == "JPEG" and "MPO" in allowed)):
        raise ImageRejected("Dosyanın içeriği uzantısıyla uyuşmuyor ya da bir fotoğraf değil.")

    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        try:
            with Image.open(io.BytesIO(data), formats=DECODERS) as probe:
                fmt = probe.format or ""
                w, h = probe.size
                if fmt not in allowed:
                    raise ImageRejected("Dosyanın içeriği uzantısıyla uyuşmuyor.")
                if w < MIN_SIDE or h < MIN_SIDE:
                    raise ImageRejected("Fotoğraf çok küçük. En az 32 × 32 piksel olmalı.")
                if w > MAX_SIDE or h > MAX_SIDE or w * h > MAX_PIXELS:
                    raise ImageRejected("Fotoğrafın çözünürlüğü çok yüksek (en fazla 50 megapiksel).")
                probe.verify()  # structure check; the object cannot be used after this
            with Image.open(io.BytesIO(data), formats=DECODERS) as im:
                if fmt in ("JPEG", "MPO"):
                    # decode big phone photos at a reduced scale: much faster, and the
                    # model only needs 224 x 224 (never below 4x that size)
                    im.draft("RGB", (896, 896))
                im.load()
                im = ImageOps.exif_transpose(im)
                if im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info):
                    rgba = im.convert("RGBA")
                    background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                    im = Image.alpha_composite(background, rgba)
                rgb = im.convert("RGB")
        except ImageRejected:
            raise
        except (Image.DecompressionBombError, Image.DecompressionBombWarning):
            raise ImageRejected("Fotoğrafın çözünürlüğü çok yüksek (en fazla 50 megapiksel).") from None
        except Exception:  # any decoder error: corrupt or crafted file
            raise ImageRejected("Fotoğraf açılamadı; dosya bozuk olabilir.") from None
    return CheckedImage(image=rgb, name=path.name, format=fmt, original_size=(w, h))
