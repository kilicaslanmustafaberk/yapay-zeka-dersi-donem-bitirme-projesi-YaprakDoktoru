"""Interface language: Turkish (tr) or English (en).

The language is chosen once, at start-up, in this order:
  1. the command line: --lang en  (or --lang=en)
  2. YaprakDoktoru.ini next to the program. The installer writes the language
     picked on its first page there:  [Settings]  Language=en
  3. the display language of the computer: Turkish -> tr, anything else -> en
Only the codes in LANGUAGES are accepted; any other value is ignored.

Every text the user can see is in TEXTS, so the two languages always have the
same keys (tests/test_language.py checks this). Disease texts are in
info/disease_info.csv (Turkish) and info/disease_info_en.csv (English).
"""

import configparser
import sys
from pathlib import Path

LANGUAGES = ("tr", "en")
SETTINGS_FILE = "YaprakDoktoru.ini"
MAX_SETTINGS_BYTES = 4096

TEXTS = {
    "tr": {
        "warning": "Bu sonuç tahmindir, kesin teşhis için ziraat mühendisine danışın.",
        "files_broken": "Uygulama dosyaları eksik ya da bozuk. Uygulamayı yeniden kurun.",
        "unexpected": "Beklenmeyen bir hata oldu. Başka bir fotoğraf deneyin.",
        # window
        "model": "Model",
        "recommended": " (önerilen)",
        "model_choice": "Model seçimi",
        "about": "Hakkında",
        "choose_photo": "Fotoğraf seç",
        "file_filter": "Fotoğraflar (*.jpg *.jpeg *.png *.webp *.bmp)",
        "one_photo": "Aynı anda tek fotoğraf bırakın.",
        "analysing": "İnceleniyor…",
        "drop_here": "Yaprak fotoğrafını buraya bırakın",
        "photo_area": "Fotoğraf alanı",
        "intro_title": "Bir yaprak fotoğrafı seçin",
        "intro_plants": "Tanıdığı bitkiler: {plants}. Uygulama yaprakta görülen hastalığı tahmin eder, "
                        "hastalık hakkında kısa bilgi ve genel öneriler verir.",
        "intro_tip": "En iyi sonuç için tek bir yaprağı yakından, net ve gün ışığında çekin. "
                     "Fotoğraf bilgisayarınızdan çıkmaz; uygulama internete bağlanmaz.",
        # result
        "cause": "Etken: {cause}",
        "probability": "Olasılık %{p}",
        "probability_unsure": "Olasılık %{p}; dikey çizgi gereken en düşük değer",
        "needed_tooltip": "Kesin sonuç için gereken olasılık: %{t}",
        "symptoms": "Belirtiler",
        "advice": "Ne yapabilirsiniz",
        "others": "Diğer olasılıklar",
        "other_line": "{plant}: {name}  %{p}",
        "sources": "Bilginin kaynağı",
        "timing": "{model} modeliyle {ms} ms içinde hesaplandı",
        "no_result": "Sonuç yok",
        "unsure_title": "Bu fotoğraftaki yaprağı tanıyamadım",
        "unsure_text": "Model bu fotoğraf için yeterince emin değil: en yüksek olasılık %{p}, "
                       "sonuç göstermek için en az %{t} gerekiyor.\n\n"
                       "Şunları deneyin: yaprağı yakından ve tek başına çekin, arka planı sade tutun, "
                       "fotoğrafın net ve aydınlık olmasına dikkat edin. Yaprak tanıdığı bitkilerden biri değilse "
                       "model doğru sonuç veremez.",
        # about box
        "about_title": "{app} hakkında",
        "about_text": "Yaprak fotoğrafından bitki hastalığını tahmin eden ders projesi.\n"
                      "Mustafa Berk Kılıçaslan ve Efe Bafralı\n"
                      "Yapay Zekâ dersi, Öğr. Gör. Güney Uğurlu\n\n"
                      "Kod: MIT lisansı. Modeller: CC BY-SA 3.0 (PlantVillage veri setiyle eğitildi).\n"
                      "Ek eğitim verisi: PlantDoc (CC BY 4.0), Endonezya patates yaprağı veri seti (CC BY 4.0).\n\n"
                      "Uygulama internete bağlanmaz; fotoğraflar bilgisayarınızdan çıkmaz.\n",
        "ok": "Tamam",
        # photo check (image_guard.py)
        "img_network": "Ağ klasöründeki dosyalar açılmıyor. Fotoğrafı önce bilgisayara kopyalayın.",
        "img_type": "Bu dosya türü desteklenmiyor. JPG, PNG, WEBP veya BMP fotoğraf seçin.",
        "img_missing": "Dosya bulunamadı ya da okunamıyor.",
        "img_not_file": "Seçilen şey bir dosya değil.",
        "img_too_big": "Dosya çok büyük (en fazla 25 MB). Daha küçük bir fotoğraf seçin.",
        "img_empty": "Dosya boş ya da bozuk.",
        "img_unreadable": "Dosya okunamadı.",
        "img_mismatch": "Dosyanın içeriği uzantısıyla uyuşmuyor ya da bir fotoğraf değil.",
        "img_mismatch_short": "Dosyanın içeriği uzantısıyla uyuşmuyor.",
        "img_too_small": "Fotoğraf çok küçük. En az 32 × 32 piksel olmalı.",
        "img_too_many_pixels": "Fotoğrafın çözünürlüğü çok yüksek (en fazla 50 megapiksel).",
        "img_corrupt": "Fotoğraf açılamadı; dosya bozuk olabilir.",
        # model list and model files (model_store.py)
        "list_too_big": "Model listesi beklenenden büyük.",
        "list_bad_name": "Model listesinde geçersiz dosya adı var.",
        "list_bad_hash": "Model listesinde geçersiz parmak izi var.",
        "list_bad_threshold": "Model listesinde geçersiz eşik değeri var.",
        "list_incomplete": "Model listesi eksik.",
        "list_unreadable": "Model listesi okunamadı. Uygulamayı yeniden kurun.",
        "hint_frozen": "Uygulamayı yeniden indirin.",
        "hint_source": "Model dosyalarını projenin GitHub Releases sayfasından indirip "
                       "app/models klasörüne koyun (bkz. README).",
        "model_too_big": "{model} model dosyası beklenenden büyük.",
        "model_missing": "{model} model dosyası bulunamadı. {hint}",
        "model_changed": "{model} model dosyası değiştirilmiş ya da bozuk; güvenlik için açılmadı.",
        "model_open_failed": "{model} modeli açılamadı.",
        "model_bad_shape": "{model} modeli beklenen biçimde değil.",
    },
    "en": {
        "warning": "This result is a prediction. For a definite diagnosis, consult an agricultural engineer.",
        "files_broken": "Some of the app's files are missing or damaged. Reinstall the app.",
        "unexpected": "Something unexpected went wrong. Try another photo.",
        # window
        "model": "Model",
        "recommended": " (recommended)",
        "model_choice": "Model choice",
        "about": "About",
        "choose_photo": "Choose photo",
        "file_filter": "Photos (*.jpg *.jpeg *.png *.webp *.bmp)",
        "one_photo": "Drop one photo at a time.",
        "analysing": "Analysing…",
        "drop_here": "Drop a leaf photo here",
        "photo_area": "Photo area",
        "intro_title": "Choose a photo of a leaf",
        "intro_plants": "Plants it knows: {plants}. The app estimates which disease the leaf shows "
                        "and gives a short description and general advice.",
        "intro_tip": "For the best result, photograph a single leaf up close, in focus and in daylight. "
                     "The photo stays on your computer; the app does not connect to the internet.",
        # result
        "cause": "Cause: {cause}",
        "probability": "Probability {p}%",
        "probability_unsure": "Probability {p}%; the vertical line is the lowest value needed",
        "needed_tooltip": "Probability needed for a definite result: {t}%",
        "symptoms": "Symptoms",
        "advice": "What you can do",
        "others": "Other possibilities",
        "other_line": "{plant}: {name}  {p}%",
        "sources": "Source of the information",
        "timing": "Calculated by the {model} model in {ms} ms",
        "no_result": "No result",
        "unsure_title": "The leaf in this photo was not recognised",
        "unsure_text": "The model is not sure enough about this photo: the highest probability is {p}%, "
                       "and a result needs at least {t}%.\n\n"
                       "Try this: photograph the leaf up close and on its own, keep the background plain, "
                       "and make sure the photo is sharp and well lit. If the leaf is not from one of the "
                       "plants it knows, the model cannot give a correct result.",
        # about box
        "about_title": "About {app}",
        "about_text": "A course project that estimates plant diseases from a photo of a leaf.\n"
                      "Mustafa Berk Kılıçaslan and Efe Bafralı\n"
                      "Artificial Intelligence course, lecturer Güney Uğurlu\n\n"
                      "Code: MIT license. Models: CC BY-SA 3.0 (trained with the PlantVillage dataset).\n"
                      "Extra training data: PlantDoc (CC BY 4.0), Indonesian potato leaf dataset (CC BY 4.0).\n\n"
                      "The app does not connect to the internet; photos never leave your computer.\n",
        "ok": "OK",
        # photo check (image_guard.py)
        "img_network": "Files in network folders are not opened. Copy the photo to this computer first.",
        "img_type": "This file type is not supported. Choose a JPG, PNG, WEBP or BMP photo.",
        "img_missing": "The file was not found or cannot be read.",
        "img_not_file": "The selected item is not a file.",
        "img_too_big": "The file is too large (25 MB at most). Choose a smaller photo.",
        "img_empty": "The file is empty or damaged.",
        "img_unreadable": "The file could not be read.",
        "img_mismatch": "The file's content does not match its extension, or it is not a photo.",
        "img_mismatch_short": "The file's content does not match its extension.",
        "img_too_small": "The photo is too small. It must be at least 32 × 32 pixels.",
        "img_too_many_pixels": "The photo's resolution is too high (50 megapixels at most).",
        "img_corrupt": "The photo could not be opened; the file may be damaged.",
        # model list and model files (model_store.py)
        "list_too_big": "The model list is larger than expected.",
        "list_bad_name": "The model list contains an invalid file name.",
        "list_bad_hash": "The model list contains an invalid fingerprint.",
        "list_bad_threshold": "The model list contains an invalid threshold value.",
        "list_incomplete": "The model list is incomplete.",
        "list_unreadable": "The model list could not be read. Reinstall the app.",
        "hint_frozen": "Download the app again.",
        "hint_source": "Download the model files from the project's GitHub Releases page and put them "
                       "in the app/models folder (see README).",
        "model_too_big": "The {model} model file is larger than expected.",
        "model_missing": "The {model} model file was not found. {hint}",
        "model_changed": "The {model} model file has been changed or is damaged; it was not opened, for safety.",
        "model_open_failed": "The {model} model could not be opened.",
        "model_bad_shape": "The {model} model is not in the expected format.",
    },
}

# model names that differ from the title in models.json (which is Turkish)
MODEL_TITLES = {"en": {"simple_cnn": "Simple CNN"}}

_current = "tr"


def language() -> str:
    return _current


def set_language(code: str) -> None:
    global _current
    if code not in LANGUAGES:
        raise ValueError(f"unknown language: {code!r}")
    _current = code


def t(key: str, **values) -> str:
    """The text `key` in the current language, with {placeholders} filled in."""
    text = TEXTS[_current][key]
    return text.format(**values) if values else text


def model_title(key: str, title: str) -> str:
    return MODEL_TITLES.get(_current, {}).get(key, title)


def missing_keys() -> dict[str, set[str]]:
    """Keys that one language has and another lacks (empty when the tables match)."""
    every = set().union(*(TEXTS[c] for c in LANGUAGES))
    return {c: every - set(TEXTS[c]) for c in LANGUAGES if every - set(TEXTS[c])}


# ---- choosing the language -------------------------------------------------------

def _known(value) -> str | None:
    code = str(value).strip().lower()
    return code if code in LANGUAGES else None


def from_arguments(args: list[str]) -> str | None:
    for i, arg in enumerate(args):
        if arg.startswith("--lang="):
            return _known(arg.split("=", 1)[1])
        if arg == "--lang" and i + 1 < len(args):
            return _known(args[i + 1])
    return None


def program_folder() -> Path | None:
    """The folder of YaprakDoktoru.exe; None when run from source."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return None


def from_settings(folder: Path | None) -> str | None:
    """Language= in [Settings] of YaprakDoktoru.ini. A missing, oversized or
    unreadable file, or an unknown value, is ignored (never an error)."""
    if folder is None:
        return None
    path = folder / SETTINGS_FILE
    try:
        if not path.is_file() or path.stat().st_size > MAX_SETTINGS_BYTES:
            return None
        raw = path.read_bytes()
        text = raw.decode("utf-16") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else raw.decode("utf-8-sig")
        parser = configparser.ConfigParser(interpolation=None)
        parser.read_string(text)
        return _known(parser.get("Settings", "Language", fallback=""))
    except (OSError, UnicodeError, configparser.Error):
        return None


def from_system(ui_languages: list[str]) -> str:
    """ui_languages: the computer's display languages, most preferred first
    (e.g. QLocale.system().uiLanguages() -> ['tr-TR', 'en-US'])."""
    first = ui_languages[0].lower() if ui_languages else ""
    return "tr" if first == "tr" or first.startswith(("tr-", "tr_")) else "en"


def choose(args: list[str], folder: Path | None, ui_languages: list[str]) -> str:
    return from_arguments(args) or from_settings(folder) or from_system(ui_languages)
