"""The main window. Heavy work (checking the photo, running the model) happens in a
background thread so the window never freezes, even on a slow computer."""

from pathlib import Path

from PySide6.QtCore import QObject, QThread, Qt, Signal, Slot
from PySide6.QtGui import QImage, QKeySequence, QShortcut
from PySide6.QtWidgets import (QFileDialog, QFrame, QHBoxLayout, QLabel, QMainWindow,
                               QMessageBox, QPushButton, QScrollArea, QSizePolicy, QVBoxLayout, QWidget)

from .. import APP_NAME, __version__
from ..disease_info import WARNING, Disease, plants
from ..image_guard import FILE_FILTER, ImageRejected, load_checked
from ..model_store import Catalog, ModelError
from ..predictor import Predictor, Result
from . import theme
from .widgets import ConfidenceBar, ModelBox, PhotoMount, Section, rule, text_label

PREVIEW_SIDE = 1400


class Worker(QObject):
    """Lives in the background thread."""

    done = Signal(int, object, object)      # request id, Result, QImage (or None)
    failed = Signal(int, str)
    model_ready = Signal(str)
    model_failed = Signal(str, str)

    def __init__(self, predictor: Predictor):
        super().__init__()
        self.predictor = predictor
        self._image = None

    @Slot(str)
    def preload(self, key: str) -> None:
        try:
            self.predictor.ensure_loaded(key)
            self.model_ready.emit(key)
        except ModelError as e:
            self.model_failed.emit(key, str(e))

    @Slot(int, str, str)
    def analyse(self, request: int, key: str, path: str) -> None:
        try:
            preview = None
            if path:
                checked = load_checked(path)
                self._image = checked.image
                small = checked.image.copy()
                small.thumbnail((PREVIEW_SIDE, PREVIEW_SIDE))
                data = small.tobytes("raw", "RGB")
                preview = QImage(data, small.width, small.height, 3 * small.width,
                                 QImage.Format.Format_RGB888).copy()
            if self._image is None:
                return
            self.done.emit(request, self.predictor.predict(key, self._image), preview)
        except (ImageRejected, ModelError) as e:
            self.failed.emit(request, str(e))
        except Exception:
            self.failed.emit(request, "Beklenmeyen bir hata oldu. Başka bir fotoğraf deneyin.")


class ResultLabel(QFrame):
    """Right side: the determination label."""

    def __init__(self, fonts: dict, plant_list: list[str], parent=None):
        super().__init__(parent)
        self.setObjectName("Label")
        self.fonts = fonts
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        outer.addWidget(scroll)
        body = QWidget()
        scroll.setWidget(body)
        lay = QVBoxLayout(body)
        lay.setContentsMargins(28, 26, 28, 26)
        lay.setSpacing(14)
        self.lay = lay

        # empty state
        self.intro = QWidget()
        il = QVBoxLayout(self.intro)
        il.setContentsMargins(0, 0, 0, 0)
        il.setSpacing(10)
        il.addWidget(text_label("Bir yaprak fotoğrafı seçin", fonts["name"]))
        il.addWidget(text_label(
            f"Tanıdığı bitkiler: {', '.join(p.lower() for p in plant_list)}. "
            "Uygulama yaprakta görülen hastalığı tahmin eder, hastalık hakkında kısa bilgi ve genel öneriler verir.",
            fonts["body"]))
        il.addWidget(text_label(
            "En iyi sonuç için tek bir yaprağı yakından, net ve gün ışığında çekin. "
            "Fotoğraf bilgisayarınızdan çıkmaz; uygulama internete bağlanmaz.", fonts["body"], "Muted"))
        lay.addWidget(self.intro)

        # busy / error line
        self.status = text_label("", fonts["body"], "Muted")
        lay.addWidget(self.status)

        # result
        self.result = QWidget()
        rl = QVBoxLayout(self.result)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(12)
        self.plant = text_label("", fonts["plant"], "Muted")
        self.name = text_label("", fonts["name"])
        self.latin = text_label("", fonts["latin"])
        self.cause = text_label("", fonts["small"], "Muted")
        head = QVBoxLayout()
        head.setSpacing(2)
        for w in (self.plant, self.name, self.latin, self.cause):
            head.addWidget(w)
        rl.addLayout(head)
        self.bar = ConfidenceBar()
        self.bar_text = text_label("", fonts["small"], "Muted")
        rl.addWidget(self.bar)
        rl.addWidget(self.bar_text)

        self.unsure = QFrame()
        self.unsure.setObjectName("Unsure")
        ul = QVBoxLayout(self.unsure)
        ul.setContentsMargins(14, 12, 14, 12)
        ul.setSpacing(6)
        ul.addWidget(text_label("Bu fotoğraftaki yaprağı tanıyamadım", fonts["section"], "UnsureTitle"))
        self.unsure_text = text_label("", fonts["body"])
        ul.addWidget(self.unsure_text)
        rl.addWidget(self.unsure)

        rl.addWidget(rule())
        self.description = Section("Belirtiler", fonts)
        self.advice = Section("Ne yapabilirsiniz", fonts)
        self.others = Section("Diğer olasılıklar", fonts)
        self.sources = Section("Bilginin kaynağı", fonts)
        self.sources.body.setFont(fonts["small"])
        self.sources.body.setObjectName("Muted")
        for s in (self.description, self.advice, self.others, self.sources):
            rl.addWidget(s)
        self.timing = text_label("", fonts["small"], "Muted")
        rl.addWidget(self.timing)
        lay.addWidget(self.result)
        lay.addStretch(1)
        self.show_intro()

    def show_intro(self) -> None:
        self.intro.show()
        self.result.hide()
        self.status.hide()

    def show_status(self, text: str, error: bool = False) -> None:
        self.status.setObjectName("UnsureTitle" if error else "Muted")
        self.status.setFont(self.fonts["section"] if error else self.fonts["body"])
        self.status.style().unpolish(self.status)
        self.status.style().polish(self.status)
        self.status.setText(text)
        self.status.show()

    def show_result(self, r: Result, table: dict[str, Disease], model_title: str) -> None:
        self.intro.hide()
        self.status.hide()
        best = r.top[0]
        d = table[best.class_name]
        self.result.show()
        if r.recognised:
            self.plant.setText(d.plant)
            self.name.setText(d.name)
            self.latin.setText(d.scientific)
            self.latin.setVisible(bool(d.scientific))
            self.cause.setText(f"Etken: {d.cause.lower()}" if d.cause else "")
            self.cause.setVisible(bool(d.cause))
            self.unsure.hide()
            self.description.set_text(d.description)
            self.advice.set_text(d.advice)
            self.sources.set_text("\n".join(d.sources))
            self.bar_text.setText(f"Olasılık %{best.probability * 100:.0f}")
        else:
            for w in (self.plant, self.latin, self.cause):
                w.hide()
            self.name.setText("Sonuç yok")
            self.unsure.show()
            self.unsure_text.setText(
                f"Model bu fotoğraf için yeterince emin değil: en yüksek olasılık %{best.probability * 100:.0f}, "
                f"sonuç göstermek için en az %{r.threshold * 100:.0f} gerekiyor.\n\n"
                "Şunları deneyin: yaprağı yakından ve tek başına çekin, arka planı sade tutun, "
                "fotoğrafın net ve aydınlık olmasına dikkat edin. Yaprak tanıdığı bitkilerden biri değilse "
                "model doğru sonuç veremez.")
            for s in (self.description, self.advice, self.sources):
                s.set_text("")
            self.bar_text.setText(f"Olasılık %{best.probability * 100:.0f}; dikey çizgi gereken en düşük değer")
        self.bar.set(best.probability, r.threshold, not r.recognised)
        others = [g for g in r.top[1:] if g.probability >= 0.01]
        self.others.set_text("\n".join(f"{table[g.class_name].plant}: {table[g.class_name].name}  "
                                       f"%{g.probability * 100:.0f}" for g in others) if r.recognised else "")
        self.timing.setText(f"{model_title} modeliyle {r.milliseconds:.0f} ms içinde hesaplandı")


class MainWindow(QMainWindow):
    request_analysis = Signal(int, str, str)
    request_preload = Signal(str)

    def __init__(self, catalog: Catalog, table: dict[str, Disease]):
        super().__init__()
        self.catalog, self.table = catalog, table
        self.fonts = theme.fonts()
        self.request_id = 0
        self.has_photo = False
        self.setWindowTitle(APP_NAME)
        self.resize(1180, 760)
        self.setMinimumSize(900, 600)
        self.setAcceptDrops(True)  # a photo can be dropped anywhere on the window

        root = QWidget()
        root.setObjectName("Root")
        self.setCentralWidget(root)
        v = QVBoxLayout(root)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)

        # top bar
        top = QFrame()
        top.setObjectName("TopBar")
        th = QHBoxLayout(top)
        th.setContentsMargins(24, 12, 24, 12)
        th.addWidget(text_label(APP_NAME, self.fonts["brand"], wrap=False))
        th.addStretch(1)
        model_label = text_label("Model", self.fonts["body"], "Muted", wrap=False)
        th.addWidget(model_label)
        self.model_box = ModelBox()
        for key, m in catalog.models.items():
            self.model_box.addItem(m.title + (" (önerilen)" if m.default else ""), key)
        self.model_box.setCurrentIndex(list(catalog.models).index(catalog.default_key))
        self.model_box.setAccessibleName("Model seçimi")
        model_label.setBuddy(self.model_box)
        th.addWidget(self.model_box)
        about = QPushButton("Hakkında")
        about.setObjectName("Quiet")
        about.clicked.connect(self.show_about)
        th.addSpacing(8)
        th.addWidget(about)
        v.addWidget(top)

        # middle: specimen + label
        mid = QHBoxLayout()
        mid.setContentsMargins(24, 20, 24, 20)
        mid.setSpacing(20)
        left = QVBoxLayout()
        left.setSpacing(12)
        self.mount = PhotoMount(self.fonts)
        self.mount.file_dropped.connect(self.analyse_file)
        left.addWidget(self.mount, 1)
        row = QHBoxLayout()
        self.open_button = QPushButton("Fotoğraf seç")
        self.open_button.clicked.connect(self.choose_file)
        self.file_name = text_label("", self.fonts["small"], "Muted", wrap=False)
        self.file_name.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        row.addWidget(self.open_button)
        row.addSpacing(10)
        row.addWidget(self.file_name, 1)
        left.addLayout(row)
        mid.addLayout(left, 11)
        self.label = ResultLabel(self.fonts, plants(table))
        self.label.setMinimumWidth(380)
        mid.addWidget(self.label, 9)
        v.addLayout(mid, 1)

        # footer: the warning is always visible
        foot = QFrame()
        foot.setObjectName("Footer")
        fh = QHBoxLayout(foot)
        fh.setContentsMargins(24, 10, 24, 10)
        fh.addWidget(text_label(WARNING, self.fonts["small"]))
        v.addWidget(foot)

        QShortcut(QKeySequence.StandardKey.Open, self, activated=self.choose_file)

        # background thread
        self.thread = QThread(self)
        self.worker = Worker(Predictor(catalog))
        self.worker.moveToThread(self.thread)
        self.request_analysis.connect(self.worker.analyse)
        self.request_preload.connect(self.worker.preload)
        self.worker.done.connect(self.on_done)
        self.worker.failed.connect(self.on_failed)
        self.worker.model_failed.connect(self.on_model_failed)
        self.thread.start()
        self.model_box.currentIndexChanged.connect(self.on_model_changed)
        self.pending_name = ""
        self.request_preload.emit(self.current_model())
        self.open_button.setFocus()

    # drag and drop on the whole window (the photo area has its own highlight)
    def dragEnterEvent(self, event):
        urls = event.mimeData().urls() if event.mimeData().hasUrls() else []
        if len(urls) == 1 and urls[0].isLocalFile():
            event.acceptProposedAction()

    def dropEvent(self, event):
        urls = event.mimeData().urls() if event.mimeData().hasUrls() else []
        if len(urls) == 1 and urls[0].isLocalFile():
            event.acceptProposedAction()
            self.analyse_file(urls[0].toLocalFile())
        elif len(urls) > 1:
            self.label.show_status("Aynı anda tek fotoğraf bırakın.", error=True)

    def current_model(self) -> str:
        return self.model_box.currentData()

    def choose_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Fotoğraf seç", "", FILE_FILTER)
        if path:
            self.analyse_file(path)

    @Slot(str)
    def analyse_file(self, path: str) -> None:
        self.request_id += 1
        self.pending_name = Path(path).name
        self.label.show_status("İnceleniyor…")
        self.request_analysis.emit(self.request_id, self.current_model(), path)

    def on_model_changed(self) -> None:
        if self.has_photo:  # same photo, other model
            self.request_id += 1
            self.label.show_status("İnceleniyor…")
            self.request_analysis.emit(self.request_id, self.current_model(), "")
        else:
            self.request_preload.emit(self.current_model())

    @Slot(int, object, object)
    def on_done(self, request: int, result: Result, preview) -> None:
        if request != self.request_id:  # an older request finished late
            return
        if preview is not None:
            self.mount.set_image(preview)
            self.has_photo = True
            self.file_name.setText(self.pending_name)
        self.label.show_result(result, self.table, self.catalog.models[result.model_key].title)

    @Slot(int, str)
    def on_failed(self, request: int, message: str) -> None:
        if request != self.request_id:
            return
        self.label.show_status(message, error=True)

    @Slot(str, str)
    def on_model_failed(self, key: str, message: str) -> None:
        self.label.show_status(message, error=True)

    def show_about(self) -> None:
        box = QMessageBox(self)
        box.setWindowTitle(f"{APP_NAME} hakkında")
        box.setIconPixmap(self.windowIcon().pixmap(64, 64))
        box.setTextFormat(Qt.TextFormat.PlainText)
        box.setText(f"{APP_NAME} {__version__}")
        box.setInformativeText(
            "Yaprak fotoğrafından bitki hastalığını tahmin eden ders projesi.\n"
            "Mustafa Berk Kılıçaslan ve Efe Bafralı\n"
            "Yapay Zekâ dersi, Öğr. Gör. Güney Uğurlu\n\n"
            "Kod: MIT lisansı. Modeller: CC BY-SA 3.0 (PlantVillage veri setiyle eğitildi).\n"
            "Ek eğitim verisi: PlantDoc (CC BY 4.0), Endonezya patates yaprağı veri seti (CC BY 4.0).\n\n"
            "Uygulama internete bağlanmaz; fotoğraflar bilgisayarınızdan çıkmaz.\n"
            + WARNING)
        box.setStandardButtons(QMessageBox.StandardButton.Ok)
        box.button(QMessageBox.StandardButton.Ok).setText("Tamam")
        box.exec()

    def closeEvent(self, event) -> None:
        self.thread.quit()
        self.thread.wait(3000)
        super().closeEvent(event)
