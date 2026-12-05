"""Language tests: both languages have every text, the language is chosen in the
documented order, and a broken settings file can never stop the app.

Run (app environment, from the app folder):
    ..\\.venv-app\\Scripts\\python.exe -m unittest discover -s tests -v
"""

import csv
import re
import string
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from yaprak_doktoru import i18n  # noqa: E402
from yaprak_doktoru import image_guard as g  # noqa: E402
from yaprak_doktoru.disease_info import load_diseases  # noqa: E402
from yaprak_doktoru.model_store import read_catalog  # noqa: E402
from yaprak_doktoru.paths import INFO_DIR  # noqa: E402


TURKISH_LETTERS = set("çğıöşüÇĞİÖŞÜ")
# Turkish words that could slip into English texts without Turkish letters
TURKISH_WORDS = re.compile(r"\b(ve|vb|veya|eski|ya da|bkz|mantar|etken)\b", re.IGNORECASE)


def placeholders(text: str) -> set[str]:
    return {name for _, name, _, _ in string.Formatter().parse(text) if name}


class TextTableTests(unittest.TestCase):
    def test_both_languages_have_the_same_keys(self):
        self.assertEqual(i18n.missing_keys(), {})

    def test_same_placeholders_in_both_languages(self):
        for key, turkish in i18n.TEXTS["tr"].items():
            self.assertEqual(placeholders(turkish), placeholders(i18n.TEXTS["en"][key]), key)

    def test_no_turkish_letters_in_english_texts(self):
        allowed = {"about_text"}  # team names are written as they are
        for key, text in i18n.TEXTS["en"].items():
            if key not in allowed:
                self.assertFalse(set(text) & TURKISH_LETTERS, key)
                self.assertIsNone(TURKISH_WORDS.search(text), key)

    def test_english_disease_table_matches_the_turkish_one(self):
        classes = read_catalog().classes
        turkish = load_diseases(classes, "tr")
        english = load_diseases(classes, "en")
        self.assertEqual(list(turkish), list(english))
        for name in classes:
            tr, en = turkish[name], english[name]
            self.assertEqual((tr.sources, tr.healthy), (en.sources, en.healthy))
            self.assertTrue(en.name and en.description and en.advice and en.plant, name)
            self.assertEqual(bool(tr.cause), bool(en.cause), name)
            # the Latin genus is the same in both tables (only connecting words are translated)
            self.assertEqual(tr.scientific.split()[:1], en.scientific.split()[:1], name)
            shown = " ".join((en.plant, en.name, en.scientific, en.cause, en.description, en.advice))
            self.assertFalse(set(shown) & TURKISH_LETTERS, name)
            self.assertIsNone(TURKISH_WORDS.search(shown), name)

    def test_english_table_has_no_extra_rows(self):
        with (INFO_DIR / "disease_info_en.csv").open(encoding="utf-8", newline="") as f:
            rows = [r["class"] for r in csv.DictReader(f)]
        self.assertEqual(sorted(rows), sorted(read_catalog().classes))


class ChoosingTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp())

    def write(self, data: bytes) -> None:
        (self.folder / i18n.SETTINGS_FILE).write_bytes(data)

    def test_command_line(self):
        self.assertEqual(i18n.from_arguments(["--lang", "en"]), "en")
        self.assertEqual(i18n.from_arguments(["--lang=TR"]), "tr")
        self.assertIsNone(i18n.from_arguments(["--lang", "de"]))
        self.assertIsNone(i18n.from_arguments(["--lang"]))
        self.assertIsNone(i18n.from_arguments([]))

    def test_installer_file(self):
        self.write(b"[Settings]\r\nLanguage=en\r\n")  # what Inno Setup writes
        self.assertEqual(i18n.from_settings(self.folder), "en")
        self.write("[Settings]\r\nLanguage=tr\r\n".encode("utf-16"))
        self.assertEqual(i18n.from_settings(self.folder), "tr")

    def test_bad_settings_files_are_ignored(self):
        self.assertIsNone(i18n.from_settings(self.folder))  # no file
        self.assertIsNone(i18n.from_settings(None))         # run from source
        for data in (b"Language=en", b"[Settings]\nLanguage=de\n", b"\xff\x00\x81garbage",
                     b"[Settings]\nLanguage=en\n" + b"#" * i18n.MAX_SETTINGS_BYTES):
            self.write(data)
            self.assertIsNone(i18n.from_settings(self.folder), data[:30])
        (self.folder / i18n.SETTINGS_FILE).unlink()
        (self.folder / i18n.SETTINGS_FILE).mkdir()           # a folder with that name
        self.assertIsNone(i18n.from_settings(self.folder))

    def test_system_language(self):
        self.assertEqual(i18n.from_system(["tr-TR", "en-US"]), "tr")
        self.assertEqual(i18n.from_system(["tr"]), "tr")
        self.assertEqual(i18n.from_system(["en-GB", "tr-TR"]), "en")
        self.assertEqual(i18n.from_system(["de-DE"]), "en")
        self.assertEqual(i18n.from_system([]), "en")

    def test_order(self):
        self.write(b"[Settings]\nLanguage=en\n")
        self.assertEqual(i18n.choose(["--lang", "tr"], self.folder, ["en-US"]), "tr")  # command line first
        self.assertEqual(i18n.choose([], self.folder, ["tr-TR"]), "en")              # then the installer
        self.assertEqual(i18n.choose([], None, ["tr-TR"]), "tr")                     # then the computer

    def test_unknown_language_is_refused(self):
        with self.assertRaises(ValueError):
            i18n.set_language("de")


class EnglishMessageTests(unittest.TestCase):
    def tearDown(self):
        i18n.set_language("tr")

    def test_photo_messages_follow_the_language(self):
        i18n.set_language("en")
        with self.assertRaises(g.ImageRejected) as ctx:
            g.load_checked("leaf.gif")
        self.assertIn("not supported", str(ctx.exception))
        i18n.set_language("tr")
        with self.assertRaises(g.ImageRejected) as ctx:
            g.load_checked("leaf.gif")
        self.assertIn("desteklenmiyor", str(ctx.exception))

    def test_model_title(self):
        i18n.set_language("en")
        self.assertEqual(i18n.model_title("simple_cnn", "Basit CNN"), "Simple CNN")
        self.assertEqual(i18n.model_title("mobilenet_v2", "MobileNetV2"), "MobileNetV2")
        i18n.set_language("tr")
        self.assertEqual(i18n.model_title("simple_cnn", "Basit CNN"), "Basit CNN")


if __name__ == "__main__":
    unittest.main()
