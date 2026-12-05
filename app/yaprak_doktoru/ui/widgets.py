"""Small building blocks of the window."""

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QComboBox, QFrame, QLabel, QListView, QSizePolicy, QVBoxLayout, QWidget

from . import theme


def text_label(text: str = "", font=None, name: str | None = None, wrap: bool = True) -> QLabel:
    """A label that always shows PLAIN text: file names and table texts can never
    be read as HTML (no links, no images, no markup injection)."""
    label = QLabel()
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setText(text)
    label.setWordWrap(wrap)
    label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    if font is not None:
        label.setFont(font)
    if name:
        label.setObjectName(name)
    return label


class ModelBox(QComboBox):
    """Combo box with a thin chevron drawn by us (the style's arrow looked out of place)
    and a list view so every item gets the same height and padding."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setView(QListView())
        self.view().window().setWindowFlag(Qt.WindowType.NoDropShadowWindowHint, True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def paintEvent(self, event):
        super().paintEvent(event)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(QPen(QColor(theme.INK if self.hasFocus() or self.underMouse() else theme.MUTED), 1.6,
                      Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        cx, cy = self.width() - 17.0, self.height() / 2.0
        chevron = QPainterPath(QPointF(cx - 4.5, cy - 2.0))
        chevron.lineTo(QPointF(cx, cy + 2.5))
        chevron.lineTo(QPointF(cx + 4.5, cy - 2.0))
        p.drawPath(chevron)

    def enterEvent(self, event):
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event):
        self.update()
        super().leaveEvent(event)


def rule() -> QFrame:
    line = QFrame()
    line.setObjectName("Rule")
    return line


class PhotoMount(QFrame):
    """Left side: drop zone when empty, the mounted photo afterwards."""

    file_dropped = Signal(str)

    def __init__(self, fonts: dict, parent=None):
        super().__init__(parent)
        self.setObjectName("Sheet")
        self.setAcceptDrops(True)
        self.setMinimumSize(360, 360)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._pixmap: QPixmap | None = None
        self._hover = False
        self._fonts = fonts
        self.setAccessibleName("Fotoğraf alanı")

    def set_image(self, image: QImage | None) -> None:
        self._pixmap = QPixmap.fromImage(image) if image is not None else None
        self.update()

    # drag and drop: one local file only
    def _local_file(self, event) -> str | None:
        urls = event.mimeData().urls() if event.mimeData().hasUrls() else []
        if len(urls) == 1 and urls[0].isLocalFile():
            return urls[0].toLocalFile()
        return None

    def dragEnterEvent(self, event):
        if self._local_file(event):
            self._hover = True
            self.update()
            event.acceptProposedAction()

    def dragLeaveEvent(self, event):
        self._hover = False
        self.update()

    def dropEvent(self, event):
        self._hover = False
        self.update()
        path = self._local_file(event)
        if path:
            event.acceptProposedAction()
            self.file_dropped.emit(path)

    def paintEvent(self, event):
        super().paintEvent(event)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        area = QRectF(self.rect()).adjusted(28, 28, -28, -28)
        if self._pixmap is None:
            pen = QPen(QColor(theme.LEAF if self._hover else "#AFC0B8"), 1.5, Qt.PenStyle.DashLine)
            pen.setDashPattern([5, 4])
            p.setPen(pen)
            p.setBrush(QColor(theme.LEAF_SOFT if self._hover else theme.SHEET))
            p.drawRoundedRect(area, 4, 4)
            p.setPen(QColor(theme.MUTED))
            p.setFont(self._fonts["empty"])
            p.drawText(area.adjusted(24, 0, -24, -70), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                       "Yaprak fotoğrafını buraya bırakın")
            return
        # mounted specimen: photo on a white mat with a thin shadow line
        size = self._pixmap.size().scaled(area.size().toSize() - QSize(24, 24), Qt.AspectRatioMode.KeepAspectRatio)
        x = area.x() + (area.width() - size.width()) / 2
        y = area.y() + (area.height() - size.height()) / 2
        mat = QRectF(x - 12, y - 12, size.width() + 24, size.height() + 24)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(0, 0, 0, 18))
        p.drawRect(mat.translated(2, 3))
        p.setBrush(QColor("white"))
        p.setPen(QPen(QColor(theme.RULE), 1))
        p.drawRect(mat)
        p.drawPixmap(QRectF(x, y, size.width(), size.height()), self._pixmap, QRectF(self._pixmap.rect()))


class ConfidenceBar(QWidget):
    """Probability of the first guess, with a tick where the 'not recognised' line is."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.value = 0.0
        self.threshold = 0.0
        self.unsure = False
        self.setFixedHeight(18)
        self.setMinimumWidth(200)

    def set(self, value: float, threshold: float, unsure: bool) -> None:
        self.value, self.threshold, self.unsure = value, threshold, unsure
        self.setToolTip(f"Kesin sonuç için gereken olasılık: %{threshold * 100:.0f}")
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w = self.width() - 2
        track = QRectF(1, 6, w, 6)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(theme.RULE))
        p.drawRoundedRect(track, 3, 3)
        p.setBrush(QColor(theme.AMBER if self.unsure else theme.LEAF))
        p.drawRoundedRect(QRectF(1, 6, max(6.0, w * self.value), 6), 3, 3)
        tx = 1 + w * self.threshold
        p.setPen(QPen(QColor(theme.INK), 1.5))
        p.drawLine(int(tx), 2, int(tx), 16)


class Section(QWidget):
    """A heading and a paragraph of the result label."""

    def __init__(self, title: str, fonts: dict, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        lay.addWidget(text_label(title, fonts["section"]))
        self.body = text_label("", fonts["body"])
        lay.addWidget(self.body)

    def set_text(self, text: str) -> None:
        self.body.setText(text)
        self.setVisible(bool(text))
