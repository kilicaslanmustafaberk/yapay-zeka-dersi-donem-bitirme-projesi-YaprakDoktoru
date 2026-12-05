"""Yaprak Doktoru - start the desktop app.

From source (app environment):
    .venv-app\\Scripts\\python.exe app\\main.py              (language of the computer)
    .venv-app\\Scripts\\python.exe app\\main.py --lang en    (English; --lang tr: Turkish)
"""

import sys


def harden_windows() -> None:
    """Load DLLs only from the system and the app folder, never from the current
    working folder (protection against DLL planting / search-order hijacking)."""
    if sys.platform != "win32":
        return
    import ctypes
    k32 = ctypes.windll.kernel32
    k32.SetDllDirectoryW("")  # removes the current folder from the DLL search path
    try:  # tell Windows to show our own icon / group in the taskbar
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("YaprakDoktoru.App")
    except (AttributeError, OSError):
        pass


def self_test() -> int:
    """`YaprakDoktoru.exe --selftest`: opens every model (fingerprint check included)
    and predicts one generated photo, without a window; checks that both languages
    have every text and every disease. Exit code 0 = everything works."""
    try:
        from PIL import Image

        from yaprak_doktoru import i18n
        from yaprak_doktoru.disease_info import load_diseases
        from yaprak_doktoru.model_store import read_catalog
        from yaprak_doktoru.paths import ICON
        from yaprak_doktoru.predictor import Predictor
        catalog = read_catalog()
        if i18n.missing_keys():
            return 4
        for language in i18n.LANGUAGES:
            load_diseases(catalog.classes, language)
        predictor = Predictor(catalog)
        photo = Image.new("RGB", (640, 480), (70, 130, 60))
        for key in catalog.models:
            result = predictor.predict(key, photo)
            if not (0.0 <= result.top[0].probability <= 1.0):
                return 2
        return 0 if ICON.exists() else 3
    except Exception:
        return 1


def main() -> int:
    harden_windows()
    args = sys.argv[1:]
    if "--selftest" in args:
        return self_test()
    from PySide6.QtCore import QLocale
    from PySide6.QtGui import QIcon
    from PySide6.QtWidgets import QApplication, QMessageBox

    from yaprak_doktoru import APP_NAME, i18n
    from yaprak_doktoru.disease_info import load_diseases
    from yaprak_doktoru.model_store import ModelError, read_catalog
    from yaprak_doktoru.paths import ICON
    from yaprak_doktoru.ui import theme
    from yaprak_doktoru.ui.main_window import MainWindow

    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    # command line, then the installer's choice (YaprakDoktoru.ini), then the computer's language
    i18n.set_language(i18n.choose(args, i18n.program_folder(), QLocale.system().uiLanguages()))
    app.setStyle("Fusion")  # same look on every Windows version
    theme.apply_light(app)
    if ICON.exists():
        app.setWindowIcon(QIcon(str(ICON)))
    fonts = theme.fonts()
    app.setFont(fonts["body"])
    app.setStyleSheet(theme.STYLE)

    try:
        catalog = read_catalog()
        table = load_diseases(catalog.classes)
    except (ModelError, OSError, ValueError, KeyError) as e:
        QMessageBox.critical(None, APP_NAME, str(e) if isinstance(e, ModelError)
                             else i18n.t("files_broken"))
        return 1

    window = MainWindow(catalog, table)
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
