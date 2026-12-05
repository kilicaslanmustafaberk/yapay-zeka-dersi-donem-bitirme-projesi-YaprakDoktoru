"""Step 8.1 - draw the app icon (logo) and save it for the window and the .exe.

Example (app environment, it needs PySide6):
    .venv-app\\Scripts\\python.exe scripts\\make_icon.py

The logo: a pale leaf with its veins on a deep green square; one amber spot
(a lesion) is circled, as when a disease is pointed out on a leaf.
Small sizes leave out the fine details so the icon stays clear at 16 pixels.

Outputs, app/assets/:
    icon.png   256 x 256 (window icon)
    icon.ico   16, 20, 24, 32, 40, 48, 64, 128, 256 pixels (Windows: .exe, desktop, taskbar)
"""

import io
from pathlib import Path

from PIL import Image
from PySide6.QtCore import QBuffer, QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QGuiApplication, QImage, QPainter, QPainterPath, QPen

OUT = Path(__file__).resolve().parent.parent / "app" / "assets"
SIZES = (16, 20, 24, 32, 40, 48, 64, 128, 256)

GROUND = QColor("#24553F")
LEAF = QColor("#E9F1EB")
VEIN = QColor("#24553F")
SPOT = QColor("#C27A22")
RING = QColor("#F2C98A")


def draw(size: int) -> QImage:
    img = QImage(size, size, QImage.Format.Format_ARGB32)
    img.fill(Qt.GlobalColor.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    s = float(size)
    detail = size >= 40

    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(GROUND)
    p.drawRoundedRect(QRectF(0, 0, s, s), 0.22 * s, 0.22 * s)

    # the leaf is drawn lying along the x axis, then turned 45 degrees
    L, W = 0.80 * s, 0.28 * s
    p.translate(0.20 * s, 0.80 * s)
    p.rotate(-45)
    leaf = QPainterPath(QPointF(0, 0))
    leaf.cubicTo(QPointF(0.12 * L, -1.20 * W), QPointF(0.66 * L, -0.42 * W), QPointF(L, 0))
    leaf.cubicTo(QPointF(0.66 * L, 0.42 * W), QPointF(0.12 * L, 1.20 * W), QPointF(0, 0))
    p.setBrush(LEAF)
    p.drawPath(leaf)

    p.setPen(QPen(LEAF, max(1.2, 0.035 * s), Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
    p.drawLine(QPointF(0, 0), QPointF(-0.09 * s, 0))                      # stem
    p.setPen(QPen(VEIN, max(1.0, 0.022 * s), Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
    p.drawLine(QPointF(0.06 * L, 0), QPointF(0.84 * L, 0))                 # midrib
    if detail:                                                             # side veins
        p.setPen(QPen(VEIN, 0.014 * s, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        for x in (0.22, 0.42, 0.62):
            for side in (-1, 1):
                p.drawLine(QPointF(x * L, 0), QPointF((x + 0.14) * L, side * 0.58 * W))

    # the lesion, and the ring that points it out
    c = QPointF(0.50 * L, 0.36 * W)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(SPOT)
    r = 0.07 * s if detail else 0.09 * s
    p.drawEllipse(c, r, r)
    if detail:
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(RING, 0.026 * s))
        p.drawEllipse(c, 0.14 * s, 0.14 * s)
    p.end()
    return img


def to_pil(img: QImage) -> Image.Image:
    buf = QBuffer()
    buf.open(QBuffer.OpenModeFlag.WriteOnly)
    img.save(buf, "PNG")
    return Image.open(io.BytesIO(bytes(buf.data()))).convert("RGBA")


def main() -> None:
    QGuiApplication([])
    OUT.mkdir(parents=True, exist_ok=True)
    images = {n: to_pil(draw(n)) for n in SIZES}
    images[256].save(OUT / "icon.png")
    images[256].save(OUT / "icon.ico", sizes=[(n, n) for n in SIZES],
                     append_images=[images[n] for n in SIZES if n != 256])
    preview = Image.new("RGBA", (sum(SIZES) + 10 * len(SIZES), 256), (237, 241, 238, 255))
    x = 0
    for n in SIZES:
        preview.alpha_composite(images[n], (x, 256 - n))
        x += n + 10
    preview.save(OUT.parent.parent / "results" / "figures" / "icon_sizes.png")
    print("saved:", OUT / "icon.png", OUT / "icon.ico")


if __name__ == "__main__":
    main()
