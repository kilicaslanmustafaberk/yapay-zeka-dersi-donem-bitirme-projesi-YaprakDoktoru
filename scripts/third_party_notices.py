"""Step 8.3 - write THIRD_PARTY_NOTICES.txt: the licenses of everything inside the .exe.

Example (app environment, the one the .exe is built from):
    .venv-app\\Scripts\\python.exe -X utf8 scripts\\third_party_notices.py

Why: the .exe contains other people's software (Python, Qt / PySide6, ONNX Runtime,
NumPy, Pillow). Their licenses allow redistribution on condition that the license
texts and copyright notices travel with the program. This script collects them from
the installed packages, so the notices always match the versions that were packed.

Only what PyInstaller actually puts into the .exe is listed (checked in its build
list): flatbuffers, protobuf and packaging are installed with ONNX Runtime but are
not packed, because the app never imports them.

Output: packaging/THIRD_PARTY_NOTICES.txt (packed into the .exe, the installer and the
GitHub release).
"""

import sys
from importlib import metadata
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LICENSES = PROJECT_ROOT / "packaging" / "licenses"     # LGPL-3.0 / GPL-3.0, verbatim gnu.org texts
OUT = PROJECT_ROOT / "packaging" / "THIRD_PARTY_NOTICES.txt"
LINE = "=" * 78


def dist_files(name: str, *patterns: str) -> list[Path]:
    """License files of an installed package (from its .dist-info or package folder)."""
    dist = metadata.distribution(name)
    found = []
    for f in dist.files or []:
        low = str(f).replace("\\", "/").lower()
        if any(p in low for p in patterns):
            found.append(Path(dist.locate_file(f)))
    return sorted(set(found))


def section(title: str, version: str, license_name: str, url: str, note: str, files: list[Path]) -> str:
    parts = [LINE, f"{title} {version}".strip(), f"License: {license_name}", f"Home: {url}"]
    if note:
        parts += ["", note]
    for f in files:
        parts += ["", "-" * 78, f"[{f.name}]", "-" * 78, f.read_text(encoding="utf-8", errors="replace").strip()]
    return "\n".join(parts) + "\n\n"


def main() -> None:
    import PySide6
    from PySide6 import QtCore

    v = metadata.version
    py = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    text = [
        "Yaprak Doktoru - third-party software notices",
        "",
        "Yaprak Doktoru's own code is MIT licensed (see LICENSE). The trained models are",
        "licensed under CC BY-SA 3.0 (see the end of this file). The Windows program",
        "also contains the following software by others, each under its own license.",
        "",
    ]
    text.append(section(
        "Python", py, "Python Software Foundation License Version 2 (and the notices below)",
        "https://www.python.org", "", [Path(sys.base_prefix) / "LICENSE.txt"]))
    text.append(section(
        "Qt / Qt for Python (PySide6, shiboken6)", f"Qt {QtCore.qVersion()}, PySide6 {PySide6.__version__}",
        "GNU Lesser General Public License v3.0 (LGPL-3.0-only), which builds on the GNU GPL v3.0",
        "https://www.qt.io/qt-for-python",
        "Yaprak Doktoru uses Qt and PySide6 under the LGPL-3.0, unmodified, as separate\n"
        "libraries (DLL files). Their source code is available from The Qt Company at\n"
        "https://download.qt.io/official_releases/QtForPython/ and https://code.qt.io.\n"
        "To use a different or modified version of these libraries, install it into the\n"
        "app environment and rebuild the program with packaging/yaprak_doktoru.spec; the\n"
        "complete source code of Yaprak Doktoru is published with it.\n"
        "Qt itself contains third-party components; their licenses are listed at\n"
        "https://doc.qt.io/qt-6/licenses-used-in-qt.html",
        [LICENSES / "LGPL-3.0.txt", LICENSES / "GPL-3.0.txt"]))
    text.append(section(
        "ONNX Runtime", v("onnxruntime"), "MIT License (and the third-party notices below)",
        "https://onnxruntime.ai", "", dist_files("onnxruntime", "onnxruntime/license", "thirdpartynotices")))
    text.append(section(
        "NumPy", v("numpy"), "BSD 3-Clause License (and the notices of bundled components)",
        "https://numpy.org", "", dist_files("numpy", "licenses/")))
    text.append(section(
        "Pillow", v("pillow"), "MIT-CMU License (and the notices of bundled image libraries)",
        "https://python-pillow.github.io", "", dist_files("pillow", "licenses/")))
    text.append(section(
        "PyInstaller bootloader", v("pyinstaller"), "GPL-2.0-or-later with the PyInstaller bootloader exception",
        "https://pyinstaller.org",
        "The small start-up program inside the .exe comes from PyInstaller. Its license\n"
        "exception allows programs built with PyInstaller to be distributed under any\n"
        "license; no further conditions apply to the program.", []))
    text.append("\n".join([
        LINE,
        "Trained models (inside the program and published as ONNX files)",
        "License: Creative Commons Attribution-ShareAlike 3.0 (CC BY-SA 3.0)",
        "https://creativecommons.org/licenses/by-sa/3.0/",
        "",
        "The models were trained by Mustafa Berk Kılıçaslan and Efe Bafralı on:",
        "- PlantVillage (D. P. Hughes and M. Salathé, arXiv:1511.08060, 2015), CC BY-SA 3.0",
        "  https://github.com/spMohanty/PlantVillage-Dataset",
        "- PlantDoc (D. Singh et al., CoDS-COMAD 2020), CC BY 4.0",
        "  https://github.com/pratikkayal/PlantDoc-Dataset",
        "- Potato leaf disease dataset in uncontrolled environment (Shabrina et al.,",
        "  Data in Brief 52, 109955, 2024; doi:10.17632/ptz377bwb8.1), CC BY 4.0",
        "MobileNetV2 and EfficientNet-B0 start from ImageNet weights distributed with",
        "torchvision (BSD 3-Clause License, https://github.com/pytorch/vision).",
        "",
    ]))
    OUT.write_text("\n".join(text), encoding="utf-8", newline="\n")
    print(f"{OUT.relative_to(PROJECT_ROOT)}: {OUT.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
