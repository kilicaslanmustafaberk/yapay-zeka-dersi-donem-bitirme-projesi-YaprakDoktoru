# Yaprak Doktoru

**Plant leaf disease recognition from a photo, with a Windows desktop app.**

[Türkçe](README.tr.md) | English

Yaprak Doktoru ("leaf doctor" in Turkish) looks at a photo of a single leaf and names the most likely disease, or says the leaf looks healthy. It covers 27 classes of six plants: tomato, potato, bell pepper, apple, grape and corn. Next to the result the app shows a short description of the disease and general, non-chemical advice in Turkish, with the sources of that text.

When the model is not sure, the app does not guess: it says it could not recognise the leaf.

This is the term project of the Artificial Intelligence course (Yapay Zekâ, instructor Öğr. Gör. Güney Uğurlu). Three models were trained and compared on the same data: a small CNN designed from scratch, MobileNetV2 and EfficientNet-B0.

> The result is a prediction, not a diagnosis. For a definite diagnosis, consult an agricultural engineer.

![The app after analysing a tomato leaf photo](docs/screenshots/app_result_en.png)

## Contents

- [Results](#results)
- [Download and run (Windows)](#download-and-run-windows)
- [Run from source (Windows, macOS, Linux)](#run-from-source-windows-macos-linux)
- [Reproduce the training](#reproduce-the-training)
- [How it works](#how-it-works)
- [Security](#security)
- [Limitations](#limitations)
- [Licenses](#licenses)
- [Team](#team)

## Results

Every model was trained three times with different random seeds (42, 43, 44). The table gives the mean ± sample standard deviation of the three runs. Each test set was used once per model, after all choices had been made on validation data.

| Model | PlantVillage test accuracy | Real-photo test (PlantDoc) accuracy | PlantDoc macro F1 | ONNX file |
|---|---|---|---|---|
| Simple CNN (from scratch) | 94.8 ± 0.5 % | 49.4 ± 0.6 % | 0.474 | 1.6 MB |
| MobileNetV2 (ImageNet pretrained) | 98.0 ± 0.4 % | 56.8 ± 0.3 % | 0.553 | 9.3 MB |
| **EfficientNet-B0** (ImageNet pretrained) | **98.4 ± 0.2 %** | **57.6 ± 0.9 %** | **0.559** | 16.9 MB |

Test sets: 5,104 PlantVillage photos (27 classes), 359 PlantDoc photos (20 classes that exist in both datasets), 102 field photos of potato leaves and 270 photos of healthy tomato leaves from a dataset never used in training.

What the numbers mean:

- **Laboratory photos are easy, real photos are not.** PlantVillage photos show one leaf on a plain background. PlantDoc photos come from the internet: fields, hands, shadows, several leaves. The drop from about 98 % to about 57 % is the main finding of the project, and the reason the app has a "not recognised" answer.
- **The "not recognised" threshold** was chosen on 464 real validation photos so that at least 80 % of the answers the app does show are correct. With EfficientNet-B0 on the PlantDoc test photos, the app answers 61 % of the photos, and 71 % of those answers are correct. On healthy tomato leaves from the unseen dataset, the share shown as "diseased" drops from 63 % to 17 %.
- **Where the models fail:** diseases that look alike (bacterial spot and Septoria leaf spot on tomato, early blight and late blight on potato, northern leaf blight and gray leaf spot on corn). On the PlantVillage test set, the 72 mistakes of EfficientNet-B0 come from only 30 physical leaves, and in 66 of them the correct class is the model's second choice.
- **Speed:** one prediction takes 11–16 ms on a single core of the laptop CPU (Intel i7-14650HX). No graphics card is needed.

The app uses EfficientNet-B0 by default; the other two models can be chosen from a menu.

## Download and run (Windows)

The [Releases](https://github.com/kilicaslanmustafaberk/yapay-zeka-dersi-donem-bitirme-projesi-YaprakDoktoru/releases) page has two downloads for 64-bit Windows 10 and 11. Both contain the three models; nothing else is needed, and the app never connects to the internet.

| File | What it is |
|---|---|
| `YaprakDoktoru-1.1.0-Setup.exe` (recommended) | Installer: click **Next** until it is installed. It puts the app in your own user folder (no administrator rights needed), adds it to the Start menu and, if you leave the box ticked, to the desktop. Remove it from *Settings → Apps*. The app opens in under a second. |
| `YaprakDoktoru.exe` | Portable single file: nothing is installed, just double-click it. It unpacks itself at every start, so it opens more slowly (about 2–5 seconds). |

`SHA256SUMS.txt` on the same page lists the SHA-256 checksum of every file. To check a download, run `Get-FileHash .\YaprakDoktoru-1.1.0-Setup.exe` in PowerShell and compare the result with the list.

**Language.** The app speaks Turkish and English. The installed app uses the language chosen on the installer's first page; the portable .exe and the source version follow the display language of the computer (Turkish for Turkish Windows, English otherwise). `--lang en` or `--lang tr` on the command line overrides both.

Open the app, then drag a leaf photo onto the window or click **Choose photo** (`Ctrl+O`). JPEG, PNG, WebP and BMP files up to 25 MB are accepted. Good photos show one leaf, close up, sharp and evenly lit, with a plain background if possible.

**Windows warnings.** The programs are not code-signed (a certificate costs money that a student project does not have). Because of that:

- *Microsoft Defender SmartScreen* may show "Windows protected your PC". Click **More info**, then **Run anyway**.
- *Smart App Control* (Windows 11) blocks unsigned programs that it does not know yet, and offers no way to run them. On our own test laptop it blocked the installer and the portable .exe; it allowed the app folder of version 1.0.0 but not that of 1.1.0, because every new build is judged again. If it blocks Yaprak Doktoru on your computer, do not turn Smart App Control off; run the app from source instead (next section).

## Run from source (Windows, macOS, Linux)

**There is no ready-made package for macOS or Linux.** The installer and the .exe are Windows programs, and PyInstaller can only build a package for the system it runs on. On macOS and Linux, run the app from source. You need Python 3.13 and about 300 MB of free disk space.

1. Get the code: **Code → Download ZIP** on GitHub, or `git clone` the repository.
2. Download `efficientnet_b0.onnx`, `mobilenet_v2.onnx` and `simple_cnn.onnx` from the Releases page into `app/models/` (next to `models.json`). The models are not in the Git repository because of their size. The app checks every model file against the SHA-256 fingerprint in `models.json` and refuses a file that does not match.
3. Create an environment, install the packages and start the app.

Windows (PowerShell):

```powershell
py -3.13 -m venv .venv-app
.venv-app\Scripts\python.exe -m pip install -r requirements-app.txt
.venv-app\Scripts\python.exe app\main.py
```

macOS and Linux (Terminal):

```bash
python3.13 -m venv .venv-app
.venv-app/bin/python -m pip install -r requirements-app.txt
.venv-app/bin/python app/main.py
```

Notes for macOS and Linux:

- **Not tested.** We tested the app on Windows 11 only. Qt (PySide6), ONNX Runtime, NumPy and Pillow all support macOS and Linux, and the few Windows-only lines of the app (DLL search hardening, taskbar grouping) are skipped on other systems, so it should work. If it does not, please open an issue.
- **Python 3.13:** on macOS from [python.org](https://www.python.org/downloads/) or Homebrew (`brew install python@3.13`); on Linux from your distribution's packages or a tool such as pyenv.
- **Linux:** if Qt reports that it *could not load the Qt platform plugin "xcb"*, install the missing system library, on Debian or Ubuntu with `sudo apt install libxcb-cursor0`.
- If pip cannot find one of the pinned versions for your system, install the newest versions instead: `.venv-app/bin/python -m pip install onnxruntime PySide6-Essentials numpy pillow`.
- `app/main.py --selftest` checks the models and both languages without opening a window; exit code 0 means everything works.

Tests (31: 18 security tests and 13 language tests), on any system:

```powershell
cd app
..\.venv-app\Scripts\python.exe -m unittest discover -s tests
```

On macOS and Linux the last line is `../.venv-app/bin/python -m unittest discover -s tests`.

### Build the Windows packages yourself

```powershell
.venv-app\Scripts\python.exe -m pip install -r requirements-build.txt
.venv-app\Scripts\python.exe -X utf8 scripts\third_party_notices.py
.venv-app\Scripts\python.exe -m PyInstaller --noconfirm --clean --distpath dist --workpath build packaging\yaprak_doktoru.spec
.venv-app\Scripts\python.exe -m PyInstaller --noconfirm --clean --distpath dist --workpath build\onedir packaging\yaprak_doktoru.spec -- --onedir
& "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe" /DAppVersion=1.1.0 packaging\installer.iss
```

The lines make, in order: the license notices, the portable `dist\YaprakDoktoru.exe`, the app folder `dist\YaprakDoktoru\`, and the installer `dist\YaprakDoktoru-1.1.0-Setup.exe` (needs [Inno Setup 6](https://jrsoftware.org/isinfo.php)). A macOS or Linux package could be built with PyInstaller on that system; we have not done or tested this.

## Reproduce the training

Training uses a separate environment with PyTorch and an NVIDIA GPU (we used an RTX 5060 Laptop GPU with CUDA 13.2):

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe scripts\check_gpu.py
```

The datasets are not stored in this repository. Scripts download them into `data/` (ignored by Git):

| Script | What it does |
|---|---|
| `scripts/download_plantvillage.py` | PlantVillage photos of the 27 classes, in colour and with the background removed (about 1 GB, needs Git; pinned to one commit) |
| `scripts/download_plantdoc.py` | PlantDoc photos of the matching classes |
| `scripts/prepare_external.py --download` | Indonesian potato and Bangladeshi tomato datasets (Mendeley Data) |

Then the steps, in order (each script explains its options at the top of the file):

1. **Check and group the PlantVillage photos:** `explore_dataset.py`, `check_images.py`, `compute_embeddings.py`, `group_leaves.py`, `exclude_images.py`, `make_class_lists.py`
2. **Split 70 / 15 / 15** (training / validation / test) by leaf group: `split_dataset.py`, then `check_split_leakage.py`
3. **Prepare the real photos:** `check_plantdoc.py`, `split_plantdoc.py`, `prepare_backgrounds.py`, `prepare_external.py`
4. **Train** the 3 models × 3 seeds: `run_stage_B.py` (calls `train.py`; pauses if the GPU gets too hot)
5. **Validation predictions and threshold:** `predict_val_4B.py --stage B`, `choose_threshold.py --stage B`
6. **Final test, once:** `evaluate_B.py`, then `error_analysis.py --stage B`
7. **Export for the app:** `export_onnx.py` (writes the ONNX files and `models.json`)

All random operations use fixed seeds. The split lists, tables and figures are saved under `results/` and are part of the repository. The training curves and settings of every run are in `results/runs/<run>/<model>_seed<seed>/` (`curves.png`, `history.csv`, `config.json`). The training scripts were written for and run on Windows.

## How it works

**Data.** PlantVillage photographers took 4–7 photos of each leaf. If photos of the same leaf ended up in both training and test sets, the test score would be too high. So the photos were first grouped by physical leaf (from the dataset's leaf map where available, otherwise by file names and image similarity), and every group went to one set only. Byte-identical copies and a few wrong files were removed. The augmented copies that circulate online were not used.

**Training.** The final models learn from PlantVillage and from real photos at the same time: PlantDoc training photos and Indonesian potato field photos make up about 30 % of each batch, and 65 % of PlantVillage leaves are cut out and pasted onto real field backgrounds. Training photos are also randomly turned, mirrored, cropped, tilted, recoloured and blurred. The best epoch is chosen by the average of the laboratory and real-photo validation scores. MobileNetV2 and EfficientNet-B0 start from ImageNet weights (transfer learning); the simple CNN starts from random weights.

**App.** The trained models are converted to ONNX. Image normalisation and softmax are inside the ONNX graph, so the app only resizes the photo to 224 × 224 pixels and runs it with ONNX Runtime on the CPU. The PyTorch and ONNX versions give the same answer on 5,566 validation photos for EfficientNet-B0 (one difference in 5,566 for each of the other two). The app (PySide6) shows the top result with its probability, the threshold line, the next two guesses and the disease information from `app/info/disease_info.csv` (English: `disease_info_en.csv`, a row-by-row translation). The table contains no pesticide names or doses; every row lists its sources (`app/info/disease_sources.csv`).

```
app/
  main.py                  start the app (--selftest: check models without a window; --lang en|tr)
  yaprak_doktoru/
    image_guard.py         opens a photo safely or rejects it
    model_store.py         reads models.json, checks fingerprints, opens ONNX models
    predictor.py           photo -> top 3 guesses + "recognised or not"
    i18n.py                interface texts in Turkish and English, language choice
    disease_info.py        disease descriptions and sources
    ui/                    window, widgets, colours
  models/models.json       class list, model files, SHA-256, thresholds
  info/                    disease table (Turkish and English) and sources
  tests/                   security and language tests
scripts/                   data preparation, training, testing, export
src/                       shared training code (datasets, models)
results/                   tables, figures and test results
packaging/                 PyInstaller and installer recipes, license notices
```

## Security

The app opens files chosen by the user, so it treats every file as untrusted:

- **Photos:** the file type is checked from its content, not only from its name; only JPEG, PNG, WebP and BMP decoders are enabled. Files over 25 MB, images over 12,000 pixels per side or 50 megapixels, and "decompression bomb" headers are rejected before decoding. Network paths and device paths are refused. Error messages never include the file path.
- **Models:** file names in `models.json` may not contain folders; every model is checked against its SHA-256 fingerprint before it is loaded; ONNX Runtime runs on the CPU only.
- **No network, no code execution:** the app has no network code (Qt's network module and the TLS libraries are left out of the .exe), and it does not use `eval`, `exec` or `pickle`. Text from files is always shown as plain text, never as HTML.
- **Windows:** DLLs are not loaded from the current folder (protection against DLL planting).
- **Repository:** Git hooks stop commits that contain data folders, files over 50 MB or text that looks like a password or key. All dependency versions are pinned.

The tests in `app/tests/test_security.py` check these rules.

## Limitations

- About 57 % accuracy on real photos is far below the laboratory result. The app should be used as a first opinion only.
- The app only knows the 27 classes it was trained on. A leaf of another plant, or a disease that is not in the list, gets either "not recognised" or a wrong answer.
- Some leaves in PlantVillage may carry wrong labels. One tomato leaf group labelled "yellow leaf curl virus" is predicted as "bacterial spot" by all three models; this was not confirmed and the photos were not removed.
- About 2 % of the PlantVillage test photos still have a very similar photo in the training set. On those photos EfficientNet-B0 is correct 100 % of the time, against 98.6 % on the rest, so the effect on the overall score is small.
- The potato test score (99 %) is high because the potato test photos come from the same source as the potato training photos; it is not a general result.
- The .exe is unsigned (see [Download and run](#download-and-run-windows)).

## Licenses

- **Code:** MIT License, see [LICENSE](LICENSE).
- **Trained models** (the ONNX files and the models inside the .exe): [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). They were trained on PlantVillage, which is CC BY-SA 3.0, and its authors state that algorithms trained on the data fall under the same license.
- **Datasets** (not included in this repository; downloaded by the scripts):
  - PlantVillage: D. P. Hughes and M. Salathé, "An open access repository of images on plant health to enable the development of mobile disease diagnostics," arXiv:1511.08060, 2015. CC BY-SA 3.0. [github.com/spMohanty/PlantVillage-Dataset](https://github.com/spMohanty/PlantVillage-Dataset)
  - PlantDoc: D. Singh et al., "PlantDoc: A dataset for visual plant disease detection," CoDS-COMAD 2020. CC BY 4.0. [github.com/pratikkayal/PlantDoc-Dataset](https://github.com/pratikkayal/PlantDoc-Dataset)
  - Potato leaf disease in uncontrolled environment: Shabrina et al., *Data in Brief*, vol. 52, 109955, 2024; data doi:10.17632/ptz377bwb8.1. CC BY 4.0.
  - High-resolution tomato leaf images from Bangladesh, Mendeley Data, v1, 2025, doi:10.17632/74zvtzx9pr.1. CC BY 4.0.
- **Pretrained weights:** MobileNetV2 and EfficientNet-B0 start from the ImageNet weights shipped with torchvision (BSD-3-Clause). The torchvision documentation notes that pretrained weights may carry terms of the dataset they were trained on.
- **Screenshots** in `docs/screenshots/` show photos from the PlantDoc test set (CC BY 4.0).
- **Third-party software inside the Windows programs:** Python, Qt / PySide6, ONNX Runtime, NumPy and Pillow, each under its own license. All license texts are in [packaging/THIRD_PARTY_NOTICES.txt](packaging/THIRD_PARTY_NOTICES.txt), which is also installed next to the app.
- **Libraries:** PyTorch and torchvision (BSD-3-Clause), ONNX Runtime (MIT), PySide6 / Qt (LGPL-3.0), Pillow (MIT-CMU), NumPy (BSD-3-Clause), PyInstaller (GPL-2.0 with an exception that allows distributing the built programs).

## Team

| | GitHub |
|---|---|
| Mustafa Berk Kılıçaslan | [@kilicaslanmustafaberk](https://github.com/kilicaslanmustafaberk) |
| Efe Bafralı | [@efebafrali](https://github.com/efebafrali) |

Both members worked together on every step: decisions, running the training and the tests, reading the results, checking the disease table and testing the app. Claude Code (Anthropic) was used as a coding and writing assistant; the course report states in detail what it was used for.
