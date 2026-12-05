# PyInstaller recipe for the Windows .exe (step 8.1).
#
# Build (app environment, from the project folder):
#     .venv-app\Scripts\python.exe -m pip install -r requirements-build.txt
#     .venv-app\Scripts\python.exe -m PyInstaller --noconfirm --clean --distpath dist --workpath build packaging\yaprak_doktoru.spec
# ("python -m PyInstaller" rather than pyinstaller.exe: Smart App Control blocks the
#  unsigned pyinstaller.exe launcher; python.exe is signed.)
# Result: dist\YaprakDoktoru.exe (one file; the logo is inside the .exe)
#
# For the installer (step 8.3) the same recipe makes a folder instead of one file:
#     .venv-app\Scripts\python.exe -m PyInstaller --noconfirm --clean --distpath dist --workpath build\onedir packaging\yaprak_doktoru.spec -- --onedir
# Result: dist\YaprakDoktoru\YaprakDoktoru.exe + dist\YaprakDoktoru\_internal\
# (starts faster: nothing has to be unpacked at every start). packaging\installer.iss
# turns this folder into YaprakDoktoru-<version>-Setup.exe.
#
# What goes in: the app code, the three ONNX models and their list (models.json),
# the disease tables, the logo. Not in: PyTorch, training data, anything from ozel/.
# UPX compression is off on purpose: compressed .exe files are flagged by
# antivirus programs more often.

import argparse
from pathlib import Path

_options = argparse.ArgumentParser()
_options.add_argument("--onedir", action="store_true", help="a folder for the installer instead of one .exe")
ONEDIR = _options.parse_args().onedir

ROOT = Path(SPECPATH).parent
APP = ROOT / "app"

datas = [
    (str(APP / "models" / "models.json"), "models"),
    (str(APP / "models" / "efficientnet_b0.onnx"), "models"),
    (str(APP / "models" / "mobilenet_v2.onnx"), "models"),
    (str(APP / "models" / "simple_cnn.onnx"), "models"),
    (str(APP / "info" / "disease_info.csv"), "info"),
    (str(APP / "info" / "disease_info_en.csv"), "info"),
    (str(APP / "info" / "disease_sources.csv"), "info"),
    (str(APP / "assets" / "icon.ico"), "assets"),
    # license texts travel with the program (code: MIT; Qt, Python, ONNX Runtime ...:
    # their own licenses, collected by scripts/third_party_notices.py)
    (str(ROOT / "LICENSE"), "licenses"),
    (str(ROOT / "packaging" / "THIRD_PARTY_NOTICES.txt"), "licenses"),
]

# parts of Qt and Python the app never uses (smaller .exe, less to attack)
excludes = [
    "tkinter", "unittest", "pydoc", "xmlrpc", "ftplib", "http.server", "sqlite3", "ssl",
    "PySide6.QtNetwork", "PySide6.QtQml", "PySide6.QtQuick", "PySide6.QtQuickWidgets",
    "PySide6.QtSql", "PySide6.QtPdf", "PySide6.QtPdfWidgets", "PySide6.QtWebSockets",
    "PySide6.QtOpenGL", "PySide6.QtOpenGLWidgets", "PySide6.QtDBus", "PySide6.QtTest",
    "PySide6.QtConcurrent", "PySide6.QtXml", "PySide6.QtHelp", "PySide6.QtDesigner",
    "PySide6.QtUiTools", "PySide6.QtMultimedia", "PySide6.QtSvg", "PySide6.QtSvgWidgets",
]

a = Analysis(
    [str(APP / "main.py")],
    pathex=[str(APP)],
    datas=datas,
    excludes=excludes,
    optimize=2,
)

# Files PyInstaller picks up but the app does not need (checked by listing the .exe):
# software OpenGL, AVIF decoder (format not accepted), network / TLS libraries
# (the app never connects), unused Qt plugins and translations.
DROP = ("opengl32sw.dll", "_avif", "qt6network", "libssl", "/qdirect2d", "/qminimal", "/qoffscreen",
        "plugins/generic/", "plugins/networkinformation/", "plugins/tls/", "pyside6/translations/")
KEEP_IMAGE_PLUGINS = ("qico",)  # the window logo is an .ico file


def needed(entry) -> bool:
    name = entry[0].replace("\\", "/").lower()
    if "plugins/imageformats/" in name:
        return any(k in name for k in KEEP_IMAGE_PLUGINS)
    return not any(d in name for d in DROP)


a.binaries = [b for b in a.binaries if needed(b)]
a.datas = [d for d in a.datas if needed(d)]
pyz = PYZ(a.pure)

common = dict(
    name="YaprakDoktoru",
    icon=str(APP / "assets" / "icon.ico"),
    version=str(Path(SPECPATH) / "version_info.txt"),
    console=False,
    upx=False,
    strip=False,
    debug=False,
)

if ONEDIR:
    exe = EXE(pyz, a.scripts, [], exclude_binaries=True, **common)
    coll = COLLECT(exe, a.binaries, a.datas, name="YaprakDoktoru", upx=False, strip=False)
else:
    exe = EXE(pyz, a.scripts, a.binaries, a.datas, [], **common)
