"""Colours, fonts and the Qt style sheet. Change the look here only.

Idea: a herbarium sheet. The photo is mounted on the left like a pressed
specimen; the result on the right reads like its determination label
(Turkish name large, Latin name in italics as botanists write it).
"""

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QFontDatabase, QPalette

PAPER = "#EDF1EE"      # window background: cool, pale sage
SHEET = "#FBFCFA"      # mounting sheet / label
INK = "#18302F"        # main text: deep blue-green
MUTED = "#5A6E6A"      # secondary text
RULE = "#D3DCD7"       # thin lines
LEAF = "#2E6A4C"       # accent: confident result, buttons, focus
LEAF_SOFT = "#DCE9E1"
AMBER = "#8A5208"      # "not recognised"
AMBER_SOFT = "#F4E6CD"


def apply_light(app) -> None:
    """Always the light look: Windows dark mode must not turn the text or the
    lists dark on our light background (Qt follows the system theme by default)."""
    try:
        app.styleHints().setColorScheme(Qt.ColorScheme.Light)
    except AttributeError:  # older Qt
        pass
    pal = QPalette()
    for role, colour in ((QPalette.ColorRole.Window, PAPER), (QPalette.ColorRole.Base, SHEET),
                         (QPalette.ColorRole.AlternateBase, PAPER), (QPalette.ColorRole.Text, INK),
                         (QPalette.ColorRole.WindowText, INK), (QPalette.ColorRole.ButtonText, INK),
                         (QPalette.ColorRole.Button, SHEET), (QPalette.ColorRole.ToolTipBase, INK),
                         (QPalette.ColorRole.ToolTipText, "#FFFFFF"), (QPalette.ColorRole.PlaceholderText, MUTED),
                         (QPalette.ColorRole.Highlight, LEAF_SOFT), (QPalette.ColorRole.HighlightedText, INK),
                         (QPalette.ColorRole.Link, LEAF)):
        pal.setColor(role, QColor(colour))
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, QColor(MUTED))
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.WindowText, QColor(MUTED))
    app.setPalette(pal)


def _first(*families: str) -> str:
    available = set(QFontDatabase.families())
    return next((f for f in families if f in available), families[-1])


def fonts() -> dict[str, QFont]:
    text = _first("Segoe UI Variable Text", "Segoe UI", "Noto Sans", "DejaVu Sans")
    display = _first("Segoe UI Variable Display", "Segoe UI", "Noto Sans", "DejaVu Sans")
    latin = _first("Cambria", "Georgia", "Noto Serif", "DejaVu Serif")

    def make(family, pt, weight=QFont.Weight.Normal, italic=False):
        f = QFont(family, pt)
        f.setWeight(weight)
        f.setItalic(italic)
        f.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
        return f

    return {
        "body": make(text, 10),
        "small": make(text, 9),
        "section": make(text, 10, QFont.Weight.DemiBold),
        "plant": make(text, 10, QFont.Weight.DemiBold),
        "name": make(display, 21, QFont.Weight.DemiBold),
        "latin": make(latin, 12, italic=True),
        "brand": make(display, 13, QFont.Weight.DemiBold),
        "empty": make(display, 14),
    }


STYLE = f"""
QWidget {{ color: {INK}; }}
QMainWindow, #Root {{ background: {PAPER}; }}
#TopBar {{ background: {PAPER}; border-bottom: 1px solid {RULE}; }}
#Sheet {{ background: {SHEET}; border: 1px solid {RULE}; border-radius: 3px; }}
#Label {{ background: {SHEET}; border: 1px solid {RULE}; border-radius: 3px; }}
#Footer {{ background: {PAPER}; border-top: 1px solid {RULE}; }}
#Muted {{ color: {MUTED}; }}
#Rule {{ background: {RULE}; max-height: 1px; min-height: 1px; border: none; }}
#Unsure {{ background: {AMBER_SOFT}; border-left: 3px solid {AMBER}; }}
#UnsureTitle {{ color: {AMBER}; }}

QPushButton {{
    background: {LEAF}; color: white; border: none; border-radius: 3px;
    padding: 7px 16px;
}}
QPushButton:hover {{ background: #255A40; }}
QPushButton:pressed {{ background: #1E4A35; }}
QPushButton:focus {{ outline: none; border: 2px solid {INK}; padding: 5px 14px; }}
QPushButton#Quiet {{ background: transparent; color: {MUTED}; padding: 4px 8px; }}
QPushButton#Quiet:hover {{ color: {INK}; text-decoration: underline; }}
QPushButton#Quiet:focus {{ border: 1px solid {LEAF}; padding: 3px 7px; }}

QComboBox {{
    background: {SHEET}; border: 1px solid {RULE}; border-radius: 3px;
    padding: 5px 34px 5px 10px; min-width: 170px;
}}
QComboBox:hover {{ border-color: #AFC0B8; }}
QComboBox:focus {{ border: 1px solid {LEAF}; }}
QComboBox::drop-down {{ border: none; width: 30px; background: transparent; }}
QComboBox::down-arrow {{ image: none; width: 0; height: 0; }}
QComboBox QAbstractItemView {{
    background: {SHEET}; color: {INK}; border: 1px solid {RULE}; padding: 4px; outline: none;
}}
QComboBox QAbstractItemView::item {{ min-height: 30px; padding: 0 10px; border-radius: 2px; }}
QComboBox QAbstractItemView::item:hover {{ background: {PAPER}; }}
QComboBox QAbstractItemView::item:selected {{ background: {LEAF_SOFT}; color: {INK}; }}
QMessageBox {{ background: {SHEET}; }}
QMessageBox QLabel {{ color: {INK}; }}
QMessageBox QPushButton {{ min-width: 80px; }}
QScrollArea {{ background: transparent; border: none; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {RULE}; border-radius: 4px; min-height: 30px; }}
QScrollBar::handle:vertical:hover {{ background: #B9C6BF; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QToolTip {{ background: {INK}; color: white; border: none; padding: 4px 6px; }}
"""
