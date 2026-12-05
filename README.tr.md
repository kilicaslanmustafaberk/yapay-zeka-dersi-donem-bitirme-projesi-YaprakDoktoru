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
- [Uygulamayı indirme ve çalıştırma](#uygulamayı-indirme-ve-çalıştırma)
- [Kaynak koddan çalıştırma](#kaynak-koddan-çalıştırma)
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

## Uygulamayı indirme ve çalıştırma

Windows uygulaması (`YaprakDoktoru.exe`, tek dosya, yaklaşık 78 MB) ve üç ONNX modeli, SHA-256 özetleriyle birlikte [Releases](https://github.com/kilicaslanmustafaberk/yapay-zeka-dersi-donem-bitirme-projesi-YaprakDoktoru/releases) sayfasında. Kurulum gerekmez. Uygulama internet olmadan çalışır ve hiçbir zaman internete bağlanmaz.

Uygulamayı açın, yaprak fotoğrafını pencereye sürükleyip bırakın ya da **Fotoğraf seç** düğmesine basın (`Ctrl+O`). 25 MB'a kadar JPEG, PNG, WebP ve BMP dosyaları kabul edilir.

**Windows uyarıları.** .exe dosyası dijital olarak imzalı değil (imza sertifikası ücretli, öğrenci projesinin bütçesi yok). Bu yüzden:

- *Microsoft Defender SmartScreen* "Windows bilgisayarınızı korudu" uyarısı gösterebilir. **Ek bilgi**, ardından **Yine de çalıştır**'a basın.
- *Akıllı Uygulama Denetimi* açık olan bilgisayarlarda Windows imzasız programları engeller ve çalıştırma seçeneği sunmaz. Bu uygulama için Akıllı Uygulama Denetimi'ni kapatmayın; uygulamayı kaynak koddan çalıştırın (sonraki bölüm).

İyi fotoğraf: tek yaprak, yakından, net ve eşit ışıkla; mümkünse sade bir arka planla.

## Kaynak koddan çalıştırma

Gerekenler: Windows (Windows 11'de denendi), Python 3.13.

```powershell
py -3.13 -m venv .venv-app
.venv-app\Scripts\python.exe -m pip install -r requirements-app.txt
```

Üç `.onnx` dosyasını Releases sayfasından `app\models\` klasörüne (`models.json`'ın yanına) indirin. Uygulama her model dosyasını `models.json`'daki SHA-256 parmak iziyle karşılaştırır, uymayan dosyayı açmaz.

```powershell
.venv-app\Scripts\python.exe app\main.py
```

Güvenlik testleri (18 test):

```powershell
cd app
..\.venv-app\Scripts\python.exe -m unittest discover -s tests
```

.exe dosyasını kendiniz oluşturmak için:

```powershell
.venv-app\Scripts\python.exe -m PyInstaller --noconfirm --clean --distpath dist --workpath build packaging\yaprak_doktoru.spec
```

**Diğer işletim sistemleri.** Uygulama Python, Qt (PySide6) ve ONNX Runtime ile yazıldı; bunların hepsi macOS ve Linux'ta da çalışıyor ve Windows'a özel kod diğer sistemlerde atlanıyor. Kaynak koddan çalıştırmanın bu sistemlerde de çalışması beklenir ama denenmedi. .exe yalnızca Windows içindir; macOS ya da Linux paketi o sistemin üzerinde ayrıca oluşturulmalıdır.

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
| `scripts/download_plantvillage.py` | 27 sınıfın PlantVillage renkli fotoğrafları (yaklaşık 520 MB, Git gerekir; tek bir sürüme sabitlenmiş) |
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

Tüm rastgele işlemler sabit seed kullanır. Bölme listeleri, tablolar ve grafikler `results/` altına kaydedilir ve depoda bulunur.

## Nasıl çalışıyor?

**Veri.** PlantVillage'da her yaprak 4-7 kez fotoğraflanmış. Aynı yaprağın fotoğrafları hem eğitime hem teste düşerse test başarısı olduğundan yüksek çıkar. Bu yüzden fotoğraflar önce fiziksel yaprağa göre gruplandı (varsa veri setinin yaprak haritasından, yoksa dosya adlarından ve görsel benzerlikten) ve her grup yalnızca bir kümeye gitti. Birebir aynı kopyalar ve birkaç hatalı dosya çıkarıldı. İnternette dolaşan çoğaltılmış (augmented) kopyalar kullanılmadı.

**Eğitim.** Son modeller laboratuvar ve gerçek fotoğraflardan aynı anda öğreniyor: PlantDoc eğitim fotoğrafları ve Endonezya tarla patates fotoğrafları her yığının (batch) ortalama %30'unu oluşturuyor; PlantVillage yapraklarının %65'i arka planından ayrılıp gerçek tarla görüntülerinin üstüne yapıştırılıyor. Eğitim fotoğrafları ayrıca rastgele döndürülüyor, aynalanıyor, kırpılıyor, eğiliyor, renkleri değiştiriliyor ve bulanıklaştırılıyor. En iyi tur, laboratuvar ve gerçek fotoğraf doğrulama skorlarının ortalamasına göre seçiliyor. MobileNetV2 ve EfficientNet-B0 ImageNet ağırlıklarıyla başlıyor (transfer öğrenme, yani başka bir veri setinde öğrenilmiş bilgiyi kullanma); basit CNN rastgele ağırlıklarla başlıyor.

**Uygulama.** Eğitilen modeller ONNX biçimine çevrildi. Görüntü normalleştirme ve softmax (puanları olasılığa çevirme) ONNX dosyasının içinde; uygulama fotoğrafı yalnızca 224 × 224 piksele küçültüp ONNX Runtime ile işlemcide çalıştırıyor. PyTorch ve ONNX sürümleri EfficientNet-B0'da 5.566 doğrulama fotoğrafının hepsinde aynı cevabı veriyor (diğer iki modelde 5.566'da birer fark var). Uygulama (PySide6) en olası sonucu olasılığıyla, eşik çizgisini, sonraki iki tahmini ve `app/info/disease_info.csv` tablosundaki hastalık bilgisini gösteriyor. Bu tabloda ilaç adı ya da doz yok; her satırın kaynağı `app/info/disease_sources.csv` dosyasında.

```
app/
  main.py                  uygulamayı başlatır (--selftest: pencere açmadan modelleri sınar)
  yaprak_doktoru/
    image_guard.py         fotoğrafı güvenli biçimde açar ya da reddeder
    model_store.py         models.json'ı okur, parmak izlerini denetler, ONNX modellerini açar
    predictor.py           fotoğraf -> ilk 3 tahmin + "tanındı mı"
    disease_info.py        hastalık açıklamaları ve kaynakları
    ui/                    pencere, bileşenler, renkler
  models/models.json       sınıf listesi, model dosyaları, SHA-256, eşikler
  info/                    hastalık tablosu ve kaynaklar
  tests/test_security.py
scripts/                   veri hazırlama, eğitim, test, dışa aktarma
src/                       ortak eğitim kodu (veri setleri, modeller)
results/                   tablolar, grafikler ve test sonuçları
packaging/                 PyInstaller tarifi ve dosya sürüm bilgisi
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
- .exe imzasız (bkz. [Uygulamayı indirme ve çalıştırma](#uygulamayı-indirme-ve-çalıştırma)).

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
- **Kütüphaneler:** PyTorch ve torchvision (BSD-3-Clause), ONNX Runtime (MIT), PySide6 / Qt (LGPL-3.0), Pillow (MIT-CMU), NumPy (BSD-3-Clause), PyInstaller (oluşturulan programların dağıtımına izin veren istisnayla GPL-2.0).

## Ekip

| | GitHub |
|---|---|
| Mustafa Berk Kılıçaslan | [@kilicaslanmustafaberk](https://github.com/kilicaslanmustafaberk) |
| Efe Bafralı | [@efebafrali](https://github.com/efebafrali) |

İki üye her adımda birlikte çalıştı: kararlar, eğitimlerin ve testlerin çalıştırılması, sonuçların yorumlanması, hastalık tablosunun kontrolü ve uygulamanın denenmesi. Claude Code (Anthropic) kod ve metin yazımında yardımcı olarak kullanıldı; neler için kullanıldığı ders raporunda ayrıntılı olarak yazılıdır.
