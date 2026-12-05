# Yaprak Doktoru

**Fotoğraftan bitki yaprağı hastalığı tanıma ve Windows masaüstü uygulaması.**

Türkçe | [English](README.md)

Yaprak Doktoru, tek bir yaprağın fotoğrafına bakarak en olası hastalığı söyler ya da yaprağın sağlıklı göründüğünü belirtir. Altı bitkide 27 sınıfı tanır: domates, patates, biber, elma, üzüm ve mısır. Sonucun yanında hastalığın kısa açıklamasını, ilaç içermeyen genel önerileri ve bu bilgilerin kaynaklarını gösterir.

Model emin değilse uygulama tahmin uydurmaz, yaprağı tanıyamadığını söyler.

Proje, Yapay Zekâ dersinin (Öğr. Gör. Güney Uğurlu) dönem projesidir. Aynı veriyle üç model eğitilip karşılaştırıldı: sıfırdan tasarlanan küçük bir CNN (evrişimli sinir ağı), MobileNetV2 ve EfficientNet-B0.

> Bu sonuç tahmindir, kesin teşhis için ziraat mühendisine danışın.

![Uygulamanın bir domates yaprağı fotoğrafını incelemesi](docs/screenshots/app_result.png)

## İçindekiler

- [Sonuçlar](#sonuçlar)
- [Uygulamayı indirme ve çalıştırma (Windows)](#uygulamayı-indirme-ve-çalıştırma-windows)
- [Kaynak koddan çalıştırma (Windows, macOS, Linux)](#kaynak-koddan-çalıştırma-windows-macos-linux)
- [Eğitimi yeniden üretme](#eğitimi-yeniden-üretme)
- [Nasıl çalışıyor?](#nasıl-çalışıyor)
- [Güvenlik](#güvenlik)
- [Sınırlılıklar](#sınırlılıklar)
- [Lisanslar](#lisanslar)
- [Ekip](#ekip)

## Sonuçlar

Her model farklı rastgele başlangıç değerleriyle (seed 42, 43, 44) üç kez eğitildi. Tabloda üç eğitimin ortalaması ± örneklem standart sapması var. Her test seti, tüm seçimler doğrulama verisiyle yapıldıktan sonra her model için yalnızca bir kez kullanıldı.

| Model | PlantVillage test doğruluğu | Gerçek fotoğraf testi (PlantDoc) doğruluğu | PlantDoc makro F1 | ONNX dosyası |
|---|---|---|---|---|
| Basit CNN (sıfırdan) | %94,8 ± 0,5 | %49,4 ± 0,6 | 0,474 | 1,6 MB |
| MobileNetV2 (ImageNet ön eğitimli) | %98,0 ± 0,4 | %56,8 ± 0,3 | 0,553 | 9,3 MB |
| **EfficientNet-B0** (ImageNet ön eğitimli) | **%98,4 ± 0,2** | **%57,6 ± 0,9** | **0,559** | 16,9 MB |

Test setleri: 5.104 PlantVillage fotoğrafı (27 sınıf), 359 PlantDoc fotoğrafı (iki veri setinde ortak olan 20 sınıf), 102 tarla patates yaprağı fotoğrafı ve eğitimde hiç kullanılmamış bir veri setinden 270 sağlıklı domates yaprağı fotoğrafı.

Sayıların anlamı:

- **Laboratuvar fotoğrafı kolay, gerçek fotoğraf zor.** PlantVillage fotoğraflarında düz zemin üstünde tek yaprak var. PlantDoc fotoğrafları internetten toplanmış: tarla, el, gölge, birden çok yaprak. Başarının yaklaşık %98'den yaklaşık %57'ye düşmesi projenin ana bulgusu ve uygulamada "tanıyamadım" cevabının olmasının nedeni.
- **"Tanıyamadım" eşiği** 464 gerçek doğrulama fotoğrafıyla seçildi: uygulamanın gösterdiği cevapların en az %80'i doğru olmalı. EfficientNet-B0 ile PlantDoc test fotoğraflarının %61'ine cevap veriliyor ve bu cevapların %71'i doğru. Hiç görülmemiş veri setindeki sağlıklı domates yapraklarında "hasta" gösterilme oranı %63'ten %17'ye iniyor.
- **Modellerin yanıldığı yerler:** birbirine benzeyen hastalıklar (domateste bakteriyel leke ile septorya yaprak lekesi, patateste erken yanıklık ile mildiyö, mısırda kuzey yaprak yanıklığı ile gri yaprak lekesi). PlantVillage testinde EfficientNet-B0'ın 72 hatası yalnızca 30 yapraktan geliyor ve bunların 66'sında doğru sınıf modelin ikinci tahmini.
- **Hız:** bir tahmin, dizüstü bilgisayarın işlemcisinde (Intel i7-14650HX) tek çekirdekle 11-16 ms sürüyor. Ekran kartı gerekmiyor.

Uygulama varsayılan olarak EfficientNet-B0'ı kullanır; diğer iki model menüden seçilebilir.

## Uygulamayı indirme ve çalıştırma (Windows)

[Releases](https://github.com/kilicaslanmustafaberk/yapay-zeka-dersi-donem-bitirme-projesi-YaprakDoktoru/releases) sayfasında 64 bit Windows 10 ve 11 için iki dosya var. İkisinde de üç model hazır; başka bir şey gerekmez ve uygulama hiçbir zaman internete bağlanmaz.

| Dosya | Nedir |
|---|---|
| `YaprakDoktoru-1.1.0-Setup.exe` (önerilen) | Kurulum sihirbazı: kurulum bitene kadar **İleri**'ye basın. Uygulamayı kendi kullanıcı klasörünüze kurar (yönetici izni gerekmez), Başlat menüsüne ve kutucuk işaretli kalırsa masaüstüne ekler. *Ayarlar → Uygulamalar*'dan kaldırılabilir. Uygulama bir saniyeden kısa sürede açılır. |
| `YaprakDoktoru.exe` | Taşınabilir tek dosya: kurulum yok, çift tıklamak yeter. Her açılışta kendini geçici bir klasöre açtığı için daha yavaş açılır (yaklaşık 2-5 saniye). |

Aynı sayfadaki `SHA256SUMS.txt`, her dosyanın SHA-256 özetini listeler. İndirdiğiniz dosyayı denetlemek için PowerShell'de `Get-FileHash .\YaprakDoktoru-1.1.0-Setup.exe` çalıştırın ve sonucu listeyle karşılaştırın.

**Dil.** Uygulama Türkçe ve İngilizce kullanılabilir. Kurulan uygulama, kurulumun ilk ekranında seçilen dili kullanır; taşınabilir .exe ve kaynak koddan çalışan sürüm bilgisayarın görüntü dilini izler (Windows Türkçeyse Türkçe, değilse İngilizce). Komut satırında `--lang tr` ya da `--lang en` verilirse bu seçim geçerli olur.

Uygulamayı açın, yaprak fotoğrafını pencereye sürükleyip bırakın ya da **Fotoğraf seç** düğmesine basın (`Ctrl+O`). 25 MB'a kadar JPEG, PNG, WebP ve BMP dosyaları kabul edilir. İyi fotoğraf: tek yaprak, yakından, net ve eşit ışıkla; mümkünse sade bir arka planla.

**Windows uyarıları.** Programlar dijital olarak imzalı değil (imza sertifikası ücretli, öğrenci projesinin bütçesi yok). Bu yüzden:

- *Microsoft Defender SmartScreen* "Windows bilgisayarınızı korudu" uyarısı gösterebilir. **Ek bilgi**, ardından **Yine de çalıştır**'a basın.
- *Akıllı Uygulama Denetimi* (Windows 11) henüz tanımadığı imzasız programları engeller ve çalıştırma seçeneği sunmaz. Bizim deneme bilgisayarımızda kurulum dosyasını ve taşınabilir .exe'yi engelledi; 1.0.0 sürümünün uygulama klasörüne izin verdi, 1.1.0'ınkine vermedi, çünkü her yeni derlemeyi yeniden değerlendiriyor. Sizin bilgisayarınızda Yaprak Doktoru'nu engellerse Akıllı Uygulama Denetimi'ni kapatmayın; uygulamayı kaynak koddan çalıştırın (sonraki bölüm).

## Kaynak koddan çalıştırma (Windows, macOS, Linux)

**macOS ve Linux için hazır paket yok.** Kurulum dosyası ve .exe Windows programlarıdır; PyInstaller yalnızca üzerinde çalıştığı sistem için paket üretebilir. macOS ve Linux'ta uygulama kaynak koddan çalıştırılır. Python 3.13 ve yaklaşık 300 MB boş disk alanı gerekir.

1. Kodu alın: GitHub'da **Code → Download ZIP**, ya da depoyu `git clone` ile indirin.
2. `efficientnet_b0.onnx`, `mobilenet_v2.onnx` ve `simple_cnn.onnx` dosyalarını Releases sayfasından `app/models/` klasörüne (`models.json`'ın yanına) indirin. Modeller büyük oldukları için Git deposunda yok. Uygulama her model dosyasını `models.json`'daki SHA-256 parmak iziyle karşılaştırır, uymayan dosyayı açmaz.
3. Ortamı oluşturun, paketleri kurun ve uygulamayı başlatın.

Windows (PowerShell):

```powershell
py -3.13 -m venv .venv-app
.venv-app\Scripts\python.exe -m pip install -r requirements-app.txt
.venv-app\Scripts\python.exe app\main.py
```

macOS ve Linux (Terminal):

```bash
python3.13 -m venv .venv-app
.venv-app/bin/python -m pip install -r requirements-app.txt
.venv-app/bin/python app/main.py
```

macOS ve Linux için notlar:

- **Denenmedi.** Uygulamayı yalnızca Windows 11'de denedik. Qt (PySide6), ONNX Runtime, NumPy ve Pillow macOS ve Linux'u destekliyor; uygulamanın Windows'a özel birkaç satırı (DLL arama güvenliği, görev çubuğu gruplaması) diğer sistemlerde atlanıyor. Bu yüzden çalışması beklenir. Çalışmazsa lütfen bir issue açın.
- **Python 3.13:** macOS'ta [python.org](https://www.python.org/downloads/) ya da Homebrew'dan (`brew install python@3.13`); Linux'ta dağıtımın paketlerinden ya da pyenv gibi bir araçla.
- **Linux:** Qt *could not load the Qt platform plugin "xcb"* hatası verirse eksik sistem kütüphanesini kurun; Debian ve Ubuntu'da `sudo apt install libxcb-cursor0`.
- pip sabitlenmiş sürümlerden birini sisteminiz için bulamazsa en yeni sürümleri kurun: `.venv-app/bin/python -m pip install onnxruntime PySide6-Essentials numpy pillow`.
- `app/main.py --selftest` pencere açmadan modelleri ve iki dili sınar; çıkış kodu 0 ise her şey çalışıyor demektir.

Testler (31 test: 18 güvenlik, 13 dil testi), her sistemde:

```powershell
cd app
..\.venv-app\Scripts\python.exe -m unittest discover -s tests
```

macOS ve Linux'ta son satır `../.venv-app/bin/python -m unittest discover -s tests` olur.

### Windows paketlerini kendiniz oluşturma

```powershell
.venv-app\Scripts\python.exe -m pip install -r requirements-build.txt
.venv-app\Scripts\python.exe -X utf8 scripts\third_party_notices.py
.venv-app\Scripts\python.exe -m PyInstaller --noconfirm --clean --distpath dist --workpath build packaging\yaprak_doktoru.spec
.venv-app\Scripts\python.exe -m PyInstaller --noconfirm --clean --distpath dist --workpath build\onedir packaging\yaprak_doktoru.spec -- --onedir
& "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe" /DAppVersion=1.1.0 packaging\installer.iss
```

Satırlar sırasıyla şunları üretir: lisans bildirimleri, taşınabilir `dist\YaprakDoktoru.exe`, uygulama klasörü `dist\YaprakDoktoru\` ve kurulum dosyası `dist\YaprakDoktoru-1.1.0-Setup.exe` ([Inno Setup 6](https://jrsoftware.org/isinfo.php) gerekir). macOS ya da Linux paketi o sistemin üzerinde PyInstaller ile oluşturulabilir; bunu yapmadık ve denemedik.

## Eğitimi yeniden üretme

Eğitim, PyTorch ve NVIDIA ekran kartı olan ayrı bir ortam kullanır (biz CUDA 13.2 ile RTX 5060 Laptop GPU kullandık):

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe scripts\check_gpu.py
```

Veri setleri bu depoda yok. Betikler onları `data/` klasörüne indirir (Git bu klasörü yok sayar):

| Betik | Ne yapar |
|---|---|
| `scripts/download_plantvillage.py` | 27 sınıfın PlantVillage fotoğrafları, renkli ve arka planı silinmiş hâlleriyle (yaklaşık 1 GB, Git gerekir; tek bir sürüme sabitlenmiş) |
| `scripts/download_plantdoc.py` | Sınıfları eşleşen PlantDoc fotoğrafları |
| `scripts/prepare_external.py --download` | Endonezya patates ve Bangladeş domates veri setleri (Mendeley Data) |

Ardından sırayla şu adımlar (her betik, seçeneklerini dosyanın başında açıklar):

1. **PlantVillage fotoğraflarını kontrol etme ve gruplama:** `explore_dataset.py`, `check_images.py`, `compute_embeddings.py`, `group_leaves.py`, `exclude_images.py`, `make_class_lists.py`
2. **Yaprak gruplarına göre %70 / %15 / %15 bölme** (eğitim / doğrulama / test): `split_dataset.py`, ardından `check_split_leakage.py`
3. **Gerçek fotoğrafları hazırlama:** `check_plantdoc.py`, `split_plantdoc.py`, `prepare_backgrounds.py`, `prepare_external.py`
4. **3 model × 3 seed eğitim:** `run_stage_B.py` (`train.py`'yi çağırır; ekran kartı fazla ısınırsa eğitimi duraklatır)
5. **Doğrulama tahminleri ve eşik:** `predict_val_4B.py --stage B`, `choose_threshold.py --stage B`
6. **Tek seferlik son test:** `evaluate_B.py`, ardından `error_analysis.py --stage B`
7. **Uygulama için dışa aktarma:** `export_onnx.py` (ONNX dosyalarını ve `models.json`'ı yazar)

Tüm rastgele işlemler sabit seed kullanır. Bölme listeleri, tablolar ve grafikler `results/` altına kaydedilir ve depoda bulunur. Her eğitimin eğrileri ve ayarları `results/runs/<çalışma>/<model>_seed<seed>/` klasöründe (`curves.png`, `history.csv`, `config.json`). Eğitim betikleri Windows için yazıldı ve Windows'ta çalıştırıldı.

## Nasıl çalışıyor?

**Veri.** PlantVillage'da her yaprak 4-7 kez fotoğraflanmış. Aynı yaprağın fotoğrafları hem eğitime hem teste düşerse test başarısı olduğundan yüksek çıkar. Bu yüzden fotoğraflar önce fiziksel yaprağa göre gruplandı (varsa veri setinin yaprak haritasından, yoksa dosya adlarından ve görsel benzerlikten) ve her grup yalnızca bir kümeye gitti. Birebir aynı kopyalar ve birkaç hatalı dosya çıkarıldı. İnternette dolaşan çoğaltılmış (augmented) kopyalar kullanılmadı.

**Eğitim.** Son modeller laboratuvar ve gerçek fotoğraflardan aynı anda öğreniyor: PlantDoc eğitim fotoğrafları ve Endonezya tarla patates fotoğrafları her yığının (batch) ortalama %30'unu oluşturuyor; PlantVillage yapraklarının %65'i arka planından ayrılıp gerçek tarla görüntülerinin üstüne yapıştırılıyor. Eğitim fotoğrafları ayrıca rastgele döndürülüyor, aynalanıyor, kırpılıyor, eğiliyor, renkleri değiştiriliyor ve bulanıklaştırılıyor. En iyi tur, laboratuvar ve gerçek fotoğraf doğrulama skorlarının ortalamasına göre seçiliyor. MobileNetV2 ve EfficientNet-B0 ImageNet ağırlıklarıyla başlıyor (transfer öğrenme, yani başka bir veri setinde öğrenilmiş bilgiyi kullanma); basit CNN rastgele ağırlıklarla başlıyor.

**Uygulama.** Eğitilen modeller ONNX biçimine çevrildi. Görüntü normalleştirme ve softmax (puanları olasılığa çevirme) ONNX dosyasının içinde; uygulama fotoğrafı yalnızca 224 × 224 piksele küçültüp ONNX Runtime ile işlemcide çalıştırıyor. PyTorch ve ONNX sürümleri EfficientNet-B0'da 5.566 doğrulama fotoğrafının hepsinde aynı cevabı veriyor (diğer iki modelde 5.566'da birer fark var). Uygulama (PySide6) en olası sonucu olasılığıyla, eşik çizgisini, sonraki iki tahmini ve `app/info/disease_info.csv` tablosundaki hastalık bilgisini gösteriyor (İngilizcesi `disease_info_en.csv`, satır satır çeviri). Bu tabloda ilaç adı ya da doz yok; her satırın kaynağı `app/info/disease_sources.csv` dosyasında.

```
app/
  main.py                  uygulamayı başlatır (--selftest: pencere açmadan modelleri sınar; --lang tr|en)
  yaprak_doktoru/
    image_guard.py         fotoğrafı güvenli biçimde açar ya da reddeder
    model_store.py         models.json'ı okur, parmak izlerini denetler, ONNX modellerini açar
    predictor.py           fotoğraf -> ilk 3 tahmin + "tanındı mı"
    i18n.py                Türkçe ve İngilizce arayüz metinleri, dil seçimi
    disease_info.py        hastalık açıklamaları ve kaynakları
    ui/                    pencere, bileşenler, renkler
  models/models.json       sınıf listesi, model dosyaları, SHA-256, eşikler
  info/                    hastalık tablosu (Türkçe ve İngilizce) ve kaynaklar
  tests/                   güvenlik ve dil testleri
scripts/                   veri hazırlama, eğitim, test, dışa aktarma
src/                       ortak eğitim kodu (veri setleri, modeller)
results/                   tablolar, grafikler ve test sonuçları
packaging/                 PyInstaller ve kurulum tarifleri, lisans bildirimleri
```

## Güvenlik

Uygulama kullanıcının seçtiği dosyaları açtığı için her dosyaya güvenilmez gözüyle bakar:

- **Fotoğraflar:** dosya türü yalnızca adından değil içeriğinden de denetlenir; yalnızca JPEG, PNG, WebP ve BMP çözücüleri açıktır. 25 MB'tan büyük dosyalar, kenarı 12.000 pikseli ya da toplamı 50 megapikseli aşan görüntüler ve "sıkıştırma bombası" başlıkları çözülmeden reddedilir. Ağ yolları ve aygıt yolları kabul edilmez. Hata mesajlarında dosya yolu hiç yer almaz.
- **Modeller:** `models.json`'daki dosya adları klasör içeremez; her model açılmadan önce SHA-256 parmak iziyle denetlenir; ONNX Runtime yalnızca işlemcide çalışır.
- **Ağ yok, kod çalıştırma yok:** uygulamada ağ kodu yok (Qt'nin ağ modülü ve TLS kütüphaneleri .exe'ye konmadı); `eval`, `exec` ya da `pickle` kullanılmıyor. Dosyalardan gelen metin her zaman düz metin olarak gösterilir, HTML olarak yorumlanmaz.
- **Windows:** DLL dosyaları geçerli klasörden yüklenmez (DLL yerleştirme saldırısına karşı).
- **Depo:** Git kancaları (hook) veri klasörü, 50 MB'tan büyük dosya ya da şifre/anahtara benzeyen metin içeren commit'leri durdurur. Tüm bağımlılık sürümleri sabitlenmiştir.

Bu kuralları `app/tests/test_security.py` içindeki testler denetler.

## Sınırlılıklar

- Gerçek fotoğraflarda yaklaşık %57 doğruluk, laboratuvar sonucunun çok altında. Uygulama yalnızca ilk görüş olarak kullanılmalı.
- Uygulama yalnızca eğitildiği 27 sınıfı bilir. Başka bir bitkinin yaprağı ya da listede olmayan bir hastalık için ya "tanıyamadım" ya da yanlış bir cevap verir.
- PlantVillage'daki bazı yaprakların etiketi hatalı olabilir. "Sarı yaprak kıvırcıklık virüsü" etiketli bir domates yaprağı grubunu üç model de "bakteriyel leke" olarak tahmin ediyor; bu doğrulanmadı ve fotoğraflar çıkarılmadı.
- PlantVillage test fotoğraflarının yaklaşık %2'sinin eğitim kümesinde hâlâ çok benzer bir fotoğrafı var. EfficientNet-B0 bu fotoğraflarda %100, geri kalanında %98,6 doğru; yani genel sonuca etkisi küçük.
- Patates test sonucu (%99), patates test fotoğrafları eğitimdeki patates fotoğraflarıyla aynı kaynaktan geldiği için yüksek; genel bir sonuç değil.
- .exe imzasız (bkz. [Uygulamayı indirme ve çalıştırma](#uygulamayı-indirme-ve-çalıştırma-windows)).

## Lisanslar

- **Kod:** MIT Lisansı, bkz. [LICENSE](LICENSE).
- **Eğitilmiş modeller** (ONNX dosyaları ve .exe içindeki modeller): [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/deed.tr). Modeller CC BY-SA 3.0 lisanslı PlantVillage ile eğitildi ve veri setinin yazarları, bu veriyle eğitilen algoritmaların da aynı lisansa tabi olduğunu belirtiyor.
- **Veri setleri** (bu depoda yok; betiklerle indirilir):
  - PlantVillage: D. P. Hughes ve M. Salathé, "An open access repository of images on plant health to enable the development of mobile disease diagnostics," arXiv:1511.08060, 2015. CC BY-SA 3.0. [github.com/spMohanty/PlantVillage-Dataset](https://github.com/spMohanty/PlantVillage-Dataset)
  - PlantDoc: D. Singh vd., "PlantDoc: A dataset for visual plant disease detection," CoDS-COMAD 2020. CC BY 4.0. [github.com/pratikkayal/PlantDoc-Dataset](https://github.com/pratikkayal/PlantDoc-Dataset)
  - Kontrolsüz ortamda patates yaprağı hastalıkları: Shabrina vd., *Data in Brief*, c. 52, 109955, 2024; veri doi:10.17632/ptz377bwb8.1. CC BY 4.0.
  - Bangladeş yüksek çözünürlüklü domates yaprağı görüntüleri, Mendeley Data, v1, 2025, doi:10.17632/74zvtzx9pr.1. CC BY 4.0.
- **Ön eğitimli ağırlıklar:** MobileNetV2 ve EfficientNet-B0, torchvision'ın ImageNet ağırlıklarıyla başlar (BSD-3-Clause). torchvision belgeleri, ön eğitimli ağırlıkların eğitildikleri veri setinin koşullarını taşıyabileceğini belirtir.
- **Ekran görüntüleri** (`docs/screenshots/`): PlantDoc test kümesinden fotoğraflar içerir (CC BY 4.0).
- **Windows programlarının içindeki diğer yazılımlar:** Python, Qt / PySide6, ONNX Runtime, NumPy ve Pillow; her biri kendi lisansıyla. Tüm lisans metinleri [packaging/THIRD_PARTY_NOTICES.txt](packaging/THIRD_PARTY_NOTICES.txt) dosyasında; bu dosya uygulamanın yanına da kurulur.
- **Kütüphaneler:** PyTorch ve torchvision (BSD-3-Clause), ONNX Runtime (MIT), PySide6 / Qt (LGPL-3.0), Pillow (MIT-CMU), NumPy (BSD-3-Clause), PyInstaller (oluşturulan programların dağıtımına izin veren istisnayla GPL-2.0).

## Ekip

| | GitHub |
|---|---|
| Mustafa Berk Kılıçaslan | [@kilicaslanmustafaberk](https://github.com/kilicaslanmustafaberk) |
| Efe Bafralı | [@efebafrali](https://github.com/efebafrali) |

İki üye her adımda birlikte çalıştı: kararlar, eğitimlerin ve testlerin çalıştırılması, sonuçların yorumlanması, hastalık tablosunun kontrolü ve uygulamanın denenmesi. Claude Code (Anthropic) kod ve metin yazımında yardımcı olarak kullanıldı; neler için kullanıldığı ders raporunda ayrıntılı olarak yazılıdır.
