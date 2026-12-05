# Yaprak Doktoru

**Plant leaf disease recognition from a photo, with a Windows desktop app.**

[Türkçe](README.tr.md) | English

Yaprak Doktoru ("leaf doctor" in Turkish) looks at a photo of a single leaf and names the most likely disease, or says the leaf looks healthy. It covers 27 classes of six plants: tomato, potato, bell pepper, apple, grape and corn. Next to the result the app shows a short description of the disease and general, non-chemical advice in Turkish, with the sources of that text.

When the model is not sure, the app does not guess: it says it could not recognise the leaf.

This is the term project of the Artificial Intelligence course (Yapay Zekâ, instructor Öğr. Gör. Güney Uğurlu). Three models were trained and compared on the same data: a small CNN designed from scratch, MobileNetV2 and EfficientNet-B0.

> The result is a prediction, not a diagnosis. For a definite diagnosis, consult an agricultural engineer.

![The app after analysing a tomato leaf photo](docs/screenshots/app_result.png)

## Contents

- [Results](#results)
- [Download and run](#download-and-run)
- [Run from source](#run-from-source)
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

## Download and run

The Windows app (`YaprakDoktoru.exe`, one file, about 78 MB) and the three ONNX models are published on the [Releases](https://github.com/kilicaslanmustafaberk/yapay-zeka-dersi-donem-bitirme-projesi-YaprakDoktoru/releases) page with their SHA-256 checksums. Nothing has to be installed. The app works offline and never connects to the internet.

Open the app, then drag a leaf photo onto the window or click **Fotoğraf seç** (Choose photo; `Ctrl+O`). JPEG, PNG, WebP and BMP files up to 25 MB are accepted.

**Windows warnings.** The .exe is not code-signed (a certificate costs money that a student project does not have). Because of that:

- *Microsoft Defender SmartScreen* may show "Windows protected your PC". Click **More info**, then **Run anyway**.
- On computers where *Smart App Control* is on, Windows blocks unsigned programs and offers no way to run them. Do not turn Smart App Control off for this app; run it from source instead (next section).

Good photos: one leaf, close up, sharp and evenly lit, with a plain background if possible.

## Run from source

Requirements: Windows (tested on Windows 11), Python 3.13.

```powershell
py -3.13 -m venv .venv-app
.venv-app\Scripts\python.exe -m pip install -r requirements-app.txt
```

Download the three `.onnx` files from the Releases page into `app\models\` (next to `models.json`). The app checks every model file against the SHA-256 fingerprint in `models.json` and refuses a file that does not match.

```powershell
.venv-app\Scripts\python.exe app\main.py
```

Security tests (18 tests):

```powershell
cd app
..\.venv-app\Scripts\python.exe -m unittest discover -s tests
```

Build the .exe yourself:

```powershell
.venv-app\Scripts\python.exe -m PyInstaller --noconfirm --clean --distpath dist --workpath build packaging\yaprak_doktoru.spec
```

**Other operating systems.** The app is written in Python with Qt (PySide6) and ONNX Runtime, which all run on macOS and Linux, and the Windows-specific code is skipped on other systems. Running from source there should work but has not been tested. The .exe is Windows-only; a macOS or Linux package would have to be built on that system.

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
| `scripts/download_plantvillage.py` | PlantVillage colour images of the 27 classes (about 520 MB, needs Git; pinned to one commit) |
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

All random operations use fixed seeds. The split lists, tables and figures are saved under `results/` and are part of the repository.

## How it works

**Data.** PlantVillage photographers took 4–7 photos of each leaf. If photos of the same leaf ended up in both training and test sets, the test score would be too high. So the photos were first grouped by physical leaf (from the dataset's leaf map where available, otherwise by file names and image similarity), and every group went to one set only. Byte-identical copies and a few wrong files were removed. The augmented copies that circulate online were not used.

**Training.** The final models learn from PlantVillage and from real photos at the same time: PlantDoc training photos and Indonesian potato field photos make up about 30 % of each batch, and 65 % of PlantVillage leaves are cut out and pasted onto real field backgrounds. Training photos are also randomly turned, mirrored, cropped, tilted, recoloured and blurred. The best epoch is chosen by the average of the laboratory and real-photo validation scores. MobileNetV2 and EfficientNet-B0 start from ImageNet weights (transfer learning); the simple CNN starts from random weights.

**App.** The trained models are converted to ONNX. Image normalisation and softmax are inside the ONNX graph, so the app only resizes the photo to 224 × 224 pixels and runs it with ONNX Runtime on the CPU. The PyTorch and ONNX versions give the same answer on 5,566 validation photos for EfficientNet-B0 (one difference in 5,566 for each of the other two). The app (PySide6) shows the top result with its probability, the threshold line, the next two guesses and the disease information from `app/info/disease_info.csv`. That table contains no pesticide names or doses; every row lists its sources (`app/info/disease_sources.csv`).

```
app/
  main.py                  start the app (--selftest: check models without a window)
  yaprak_doktoru/
    image_guard.py         opens a photo safely or rejects it
    model_store.py         reads models.json, checks fingerprints, opens ONNX models
    predictor.py           photo -> top 3 guesses + "recognised or not"
    disease_info.py        disease descriptions and sources
    ui/                    window, widgets, colours
  models/models.json       class list, model files, SHA-256, thresholds
  info/                    disease table and sources (Turkish)
  tests/test_security.py
scripts/                   data preparation, training, testing, export
src/                       shared training code (datasets, models)
results/                   tables, figures and test results
packaging/                 PyInstaller recipe and file version info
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
- The .exe is unsigned (see [Download and run](#download-and-run)).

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
- **Libraries:** PyTorch and torchvision (BSD-3-Clause), ONNX Runtime (MIT), PySide6 / Qt (LGPL-3.0), Pillow (MIT-CMU), NumPy (BSD-3-Clause), PyInstaller (GPL-2.0 with an exception that allows distributing the built programs).

## Team

| | GitHub |
|---|---|
| Mustafa Berk Kılıçaslan | [@kilicaslanmustafaberk](https://github.com/kilicaslanmustafaberk) |
| Efe Bafralı | [@efebafrali](https://github.com/efebafrali) |

Both members worked together on every step: decisions, running the training and the tests, reading the results, checking the disease table and testing the app. Claude Code (Anthropic) was used as a coding and writing assistant; the course report states in detail what it was used for.
