# VOLA — Proje Savunma Raporu

**Akciğer BT Görüntülerinden Otonom Tümör Tespiti ve 3B Görselleştirme**

> Bu belge savunma sunumu için hazırlanmıştır. Teknik referans için
> [MIMARI.md](MIMARI.md) belgesine bakınız. Burada **neden** öyle yapıldığı,
> **neyin denenip terk edildiği** ve **nelerin başarılamadığı** anlatılır.

---

## İçindekiler

- [A. Problem ve Yaklaşım](#a-problem-ve-yaklaşım)
- [B. Teknoloji Seçimleri ve Gerekçeleri](#b-teknoloji-seçimleri-ve-gerekçeleri)
- [C. Denenen ve Vazgeçilen Yollar](#c-denenen-ve-vazgeçilen-yollar)
- [D. Ölçülen Sonuçlar](#d-ölçülen-sonuçlar)
- [E. Hata Bulma Metodolojisi](#e-hata-bulma-metodolojisi)
- [F. Dürüst Sınırlar](#f-dürüst-sınırlar)
- [G. Gelecek Çalışma](#g-gelecek-çalışma)
- [H. Olası Jüri Soruları](#h-olası-jüri-soruları)

---

## A. Problem ve Yaklaşım

### A.1 Problem tanımı

Akciğer kanseri teşhisinde BT görüntüleri radyolog tarafından **kesit kesit**
incelenir. Tipik bir BT hacmi 250–300 kesit içerir. Bu süreçte iki zorluk var:

1. **Zaman ve yorgunluk** — her hasta için yüzlerce kesit
2. **Uzamsal kavrayış** — tümörün hangi lobda olduğu, damarlara ve hava
   yoluna ne kadar yakın durduğu 2B kesitlerden zihinde canlandırılmak zorunda

İkinci madde özellikle **cerrahi planlama** açısından kritiktir: tümörün
rezeksiyonu planlanırken hangi segmentin alınacağı, damar yapılarıyla ilişkisi
önemlidir.

### A.2 Projenin hedefi

Bu iki zorluğa karşılık:

- Tümörü **otomatik tespit etmek** (radyoloğun gözden kaçırma riskini azaltmak,
  ikinci okuyucu rolü)
- Tümörü **anatomik bağlamıyla birlikte 3B gösterme** — loblar, hava yolu,
  arter ve ven aynı sahnede

Hedef, radyoloğun yerini almak değil; **uzamsal kavrayışı kolaylaştıran bir
görselleştirme aracı** sunmaktır. Bu, belgelerin her yerinde ve uygulamanın
içinde açıkça yazılıdır.

### A.3 Neden "sadece tümör segmentasyonu" yetmez

Bu projenin ayırt edici yanı burada. Literatürde akciğer nodülü segmentasyonu
üzerine çok sayıda çalışma var. Ancak çıktı genellikle **bir maske**dir —
2B kesit üzerinde renklendirilmiş bir bölge.

VOLA'nın yaptığı farklı: tümör maskesi, **ayrı bir kaynaktan gelen anatomik
segmentasyonla aynı koordinat uzayında birleştirilip** tek bir etkileşimli 3B
sahneye dönüştürülür. Kullanıcı lobları şeffaflaştırıp içine bakabilir,
kesit düzlemiyle modeli kesebilir, tümörün hacmini ve hangi lobda olduğunu
okuyabilir.

Teknik olarak zor olan kısım **segmentasyon değil, hizalama** idi (bkz. §C.3).

---

## B. Teknoloji Seçimleri ve Gerekçeleri

Her seçimde alternatifler değerlendirildi. Aşağıda "ne seçtik" değil,
**"neden onu değil bunu"** anlatılıyor.

### B.1 Neden 3B U-Net (2B değil)?

| Seçenek | Artı | Eksi | Karar |
|---|---|---|---|
| 2B U-Net (kesit kesit) | Az bellek, hızlı eğitim, bol veri (her kesit bir örnek) | **Z eksenindeki bağlamı göremez** | ✗ |
| **3B U-Net** | Hacimsel bağlam; tümörün üç boyutlu şekli | Çok bellek, az örnek | **✓** |
| 2.5B (komşu kesitler) | Orta yol | Tam 3B bağlam yok | ✗ |

**Gerekçe:** Tümör hacimsel bir yapıdır. Tek bir kesitte damar kesiti ile
küçük bir nodül birbirine çok benzer; ayırt edici bilgi **komşu kesitlerde**
gizlidir — damar devam eder, nodül etmez. 2B model bu bilgiyi göremez.

### B.2 Neden MONAI (saf PyTorch değil)?

U-Net'i sıfırdan yazmak mümkündü. Yazmadık çünkü:

1. **Tıbbi görüntülemeye özgü transform'lar hazır:** `Spacingd`,
   `ScaleIntensityRanged`, `RandCropByPosNegLabeld` — bunların her biri
   sıfırdan yazılsa hem zaman alır hem hata riski taşır
2. **Sözlük tabanlı transform'lar** görüntü ve etiketi birlikte dönüştürür;
   hizalama bozulmaz
3. **`sliding_window_inference`** hazır ve test edilmiş — örtüşen patch'lerin
   birleştirilmesi (blending) ince bir iştir
4. **Referans mimari** — MONAI'nin `UNet`'i literatürdeki yapıyla birebir

Saf PyTorch kullanmak "daha fazla şey öğrenmek" açısından cazipti, ama staj
süresi içinde çalışan bir ürün çıkarmak önceliklidir.

### B.3 Neden `Norm.INSTANCE` (BatchNorm değil)?

```python
norm=Norm.INSTANCE   # batch_size=2 olduğu için
```

BatchNorm, bir batch içindeki örneklerin istatistiğini (ortalama, varyans)
kullanır. `batch_size=2` ile bu istatistik **iki örnekten** hesaplanır —
son derece gürültülü. InstanceNorm her örneği kendi içinde normalize eder,
batch boyutundan bağımsızdır.

**Peki neden batch_size=2?** 96³ patch × 3B U-Net, 8 GB VRAM'e ancak bu
boyutta sığıyor. Yani bu, donanım kısıtının mimari karara dönüştüğü bir nokta.

### B.4 Neden Dice + Cross Entropy birlikte?

Tümör, hacmin **binde birinden** küçük olabilir. Bu aşırı sınıf dengesizliği
tek başına her iki kayıp fonksiyonunu da yetersiz bırakır:

| Kayıp | Tek başına sorunu |
|---|---|
| Cross Entropy | "Her şeye arka plan de" diyerek %99,9 doğruluk alır |
| Dice | Örtüşmeye odaklanır ama gradyan davranışı kararsız olabilir |

`DiceCELoss` ikisini birleştirir — bu, tıbbi segmentasyon literatüründe
yerleşik bir uygulamadır.

### B.5 Neden `pos=2, neg=1` örnekleme?

```python
RandCropByPosNegLabeld(spatial_size=[96,96,96], pos=2, neg=1, num_samples=4)
```

Hacimden tamamen rastgele patch seçilseydi, patch'lerin neredeyse tamamı
tümörsüz çıkardı — model hiç tümör görmeden eğitilirdi. Bu parametre, tümör
içeren bölgelerden **iki kat** daha sık örnekleme yapar.

Bu, veri seviyesinde sınıf dengesizliğine müdahaledir; kayıp fonksiyonundaki
müdahaleyle (B.4) birlikte çalışır.

### B.6 Neden HU penceresi [−1000, 400]?

Hounsfield Unit ölçeği: hava ≈ −1000, su = 0, yumuşak doku ≈ +40, kemik > +400.

| Sınır | Gerekçe |
|---|---|
| Alt: −1000 | Hava; akciğer parankimi bu değere yakın |
| Üst: +400 | Tümör ve yumuşak doku dahil; **kemik hariç** |

Kemiğin dahil edilmesi dinamik aralığı gereksiz genişletir ve asıl ilgilenilen
doku farklarını sıkıştırır. Bu, radyolojide "akciğer penceresi" olarak bilinen
standart bir yaklaşımdır.

### B.7 Neden organ segmentasyonu için TotalSegmentator?

Başlangıçta plan, **kendi modelimizin** lob/hava yolu/damar/tümör olmak üzere
dört sınıfı birden öğrenmesiydi. `config.yaml` içinde bu plana ait bir bölüm
hâlâ duruyor (`multi_organ_structures`).

**Vazgeçme sebebi:** Elimizdeki veri setinde (Task06_Lung) **yalnızca tümör
etiketi var.** Lob ve damar etiketi yok. Bu modeli eğitmek için:

- Ayrı etiketli veri seti bulmak veya
- Elle etiketleme yapmak (radyolog saati, aylar sürer)

gerekirdi. TotalSegmentator ise 100'den fazla anatomik yapı için önceden
eğitilmiş, yayınlanmış ve doğrulanmış bir nnU-Net modelidir.

**Bu bir "kolaya kaçma" değil, doğru mühendislik kararıdır:** var olan,
doğrulanmış bir çözümü yeniden üretmek yerine entegre etmek. Projenin özgün
katkısı tümör tespiti ve **iki kaynağın birleştirilmesindedir**.

### B.8 Neden masaüstü uygulaması (web değil)?

| Seçenek | Değerlendirme |
|---|---|
| Web uygulaması | Hasta verisi sunucuya çıkar — **mahremiyet sorunu**; hastane ağları dış bağlantıyı kısıtlar |
| **Masaüstü** | Veri bilgisayardan çıkmaz; çevrimdışı çalışır | **✓** |

Tıbbi veri mahremiyeti belirleyici oldu. Uygulama ilk model indirmesi dışında
tamamen çevrimdışı çalışır.

### B.9 Neden PyQt5 (PySide6 / Tkinter değil)?

| Seçenek | Neden olmadı |
|---|---|
| Tkinter | Gömülü tarayıcı yok, modern görünüm zor |
| PySide6 | Daha yeni Qt (6.x), WebEngine daha güncel — **ama** PyVista/pyvistaqt ekosistemi başlangıçta PyQt5 ile kuruluydu ve proje o temelde başlamıştı |
| **PyQt5** | Olgun, geniş örnek, `QDockWidget` ve `QWebEngineView` hazır | **✓** |

**Dürüst değerlendirme:** Proje bugün sıfırdan başlasaydı **PySide6 seçilirdi.**
PyQt5'in Qt 5.15 / Chromium 83 kısıtı (bkz. §C.1) projenin en çok zaman
kaybettiren teknik engeliydi. PySide6 ile Unity WebGL muhtemelen çalışacaktı.

### B.10 Neden `.glb` ara formatı?

Python mesh üretiyor, JavaScript gösteriyor. Aralarında bir sözleşme gerekiyordu.

| Seçenek | Değerlendirme |
|---|---|
| STL | Renk/materyal taşımaz — her yapı ayrı dosya olurdu |
| OBJ+MTL | İki dosya, renk var ama saydamlık zayıf |
| **glTF/GLB** | Tek binary dosya, PBR materyal, saydamlık (`alphaMode`), sahne grafiği | **✓** |

Bu kararın değeri sonradan ortaya çıktı: görselleştirme katmanı Unity'den
Three.js'e taşındığında **Python tarafında tek satır değişmedi.** İyi tanımlanmış
bir arayüzün faydası budur.

---

## C. Denenen ve Vazgeçilen Yollar

Bu bölüm savunmanın en önemli kısmıdır: neyin işe yaramadığı, neden
yaramadığı ve bundan ne öğrenildiği.

### C.1 Unity 6 WebGL — bir hafta, sonuç: terk edildi

**Plan:** 3B görselleştirmeyi Unity 6 ile yapmak, WebGL olarak derleyip
PyQt5 içindeki `QWebEngineView`'a gömmek. Unity'nin gerçekçi render motoru
(URP, gölgeler, PBR) tıbbi görselleştirmede etkileyici sonuç verecekti.

**Yapılanlar:** Unity projesi kuruldu, glTFast ile `.glb` runtime yükleme
yazıldı, orbit kamera denetimi eklendi, yapı kontrol paneli yapıldı, WebGL
derlemesi alındı ve gömüldü.

**Karşılaşılan hatalar, sırayla:**

1. `Unable to parse Build/*.framework.js! The file is corrupt` — dosya bozuk
   değildi; Unity 6'nın ürettiği JavaScript `||=` ve `??=` (mantıksal atama)
   operatörleri içeriyordu
2. Bu operatörler **Chromium 85+** gerektiriyor. PyQt5'in açık kaynak sürümü
   Qt 5.15.2 ile gelir = **Chromium 83**
3. PyQt5'i yükseltmek çözüm değildi: daha yeni Qt5 WebEngine sürümleri
   **ticari lisanslı**
4. Operatörleri eski sözdizimine çeviren bir yama betiği yazıldı
   (`patch_webgl_for_qt.py`) — bu işe yaradı, sayfa açıldı
5. Ama sahne **görünmedi**. Sebep: `unityInstance.SendMessage("RuntimeGltfLoader", ...)`
   çağrısı — Unity'nin `SendMessage`'ı **GameObject adını** ister, script adını
   değil. Sahnedeki nesnenin adı `LungModelLoader` idi
6. Düzeltildikten sonra **saydamlık kayboldu**: WebGL derlemesinde shader
   varyantları strip ediliyor, glTFast'in çalışma anında ürettiği transparent
   varyant pakete girmiyordu

**Vazgeçme kararı:** Altıncı maddede, bir haftalık uğraşın ardından. Her
düzeltilen hatanın ardından yenisi çıkıyordu ve kök neden hep aynıydı:
**Chromium 83**.

**Yerine:** Three.js r160. Projeye vendor'lanarak eklendi ve **ilk denemede
çalıştı.**

**Öğrenilen:** Gömülü bir tarayıcı motorunun sürümü, üzerine koyacağınız her
şeyi kısıtlar. Bu kısıt projenin başında ölçülmeliydi. Nitekim Three.js'e
geçerken ilk iş **Chromium 83'ün neyi desteklediğini ölçmek** oldu:

| Özellik | Chromium 83 |
|---|---|
| import map | ❌ |
| `??=` / `\|\|=` | ❌ |
| `Array.at()`, `String.replaceAll()` | ❌ |
| top-level `await`, WebXR | ❌ |
| ES modules, `?.`, `??`, WebGL 2.0 | ✅ |

Bu tablo olmadan Three.js entegrasyonu da aynı duvara toslardı — çünkü
Three.js dokümantasyonunun önerdiği **CDN + import map** yöntemi Chromium
83'te çalışmaz. Kütüphane bu yüzden indirilip `vendor/` klasörüne konuldu ve
bare specifier'lar (`from 'three'`) göreli yola çevrildi.

> **Not:** Unity projesi silinmedi. `C:\Users\iclal\LungViewer` altında
> duruyor ve ayrı bir teslimat olarak değerlendirilebilir. Vazgeçilen şey
> Unity'nin kendisi değil, **PyQt5 içine gömülmesidir.**

### C.2 PyVista 3B paneli — kaldırıldı

**Başlangıç durumu:** Arayüzde PyVista/VTK tabanlı bir 3B panel vardı
(`QtInteractor`). Hızlı doğrulama için kullanılıyordu.

**Vazgeçme sebebi:** Three.js görünümü devreye girince iki ayrı 3B görünüm
oluştu — aynı sahneyi iki farklı motorla gösteriyorlardı. Three.js tarafı
hem daha gerçekçi (PBR, environment map) hem de yapı denetimi açısından daha
zengindi.

**Yapılan:** PyVista paneli ve ona bağlı ~230 satır kod kaldırıldı:
`_build_3d_page`, `_set_camera_view`, `structure_actors` sözlüğü ve yapı
kontrollerindeki PyVista dalları.

**Dikkat edilen:** `pyvista` bağımlılığı **kaldırılmadı** — çünkü
`mesh_export.py` onu mesh üretiminde (marching cubes çıktısı + Taubin
yumuşatma) kullanmaya devam ediyor. Yalnızca Qt entegrasyonu (`pyvistaqt`)
gereksizleşti.

### C.3 MONAI `Invertd` — terk edildi, yerine basit `zoom`

**Sorun:** Tümör tahmini, ön işleme sonrası koordinat uzayında üretiliyor.
TotalSegmentator çıktıları ise **orijinal** BT uzayında. Bunları aynı sahnede
birleştirmek için tahmini geri dönüştürmek gerekiyordu.

**İlk yaklaşım:** MONAI'nin `Invertd` transform'u — uygulanan tüm dönüşümleri
ters çevirir.

**Sorun:** `CropForegroundd` görüntüyü **içeriğe bağlı, önceden bilinemeyen**
bir miktarda kırpıyor. `Invertd` bu zinciri geri almak için meta veriye
dayanıyor ve kırılgan; hata ayıklaması zor.

**Çözüm — problemi ortadan kaldırmak:** Çıkarım için ayrı bir transform
zinciri yazıldı (`get_inference_transforms_full`) ve içinden `CropForegroundd`
**çıkarıldı**. Böylece geriye tek bir dönüşüm kalıyor: `Spacingd`'nin ölçek
değişimi. Bu da basit bir oransal yeniden örneklemeyle geri alınabiliyor:

```python
zoom_factors = [o / p for o, p in zip(orig_shape, prob.shape[1:])]
full_res_prob = np.stack([zoom(prob[c], zoom_factors, order=1) for c in ...])
```

**Öğrenilen:** Karmaşık bir mekanizmayla boğuşmak yerine, **problemi
tasarımla ortadan kaldırmak** çoğu zaman daha iyidir. Bedeli: kırpma
olmadığı için çıkarım biraz daha fazla hesap yapıyor. Bu kabul edilebilir
bir takastı.

### C.4 PyInstaller ile tam paketleme — başarısız

**Plan:** Standart yaklaşım — `pyinstaller --onefile src/gui/app.py`.

**Sonuç:** "Looking for dynamic libraries" adımında **saatlerce** takıldı.
Sebep: PyTorch, MONAI, TotalSegmentator ve VTK'nin bağımlılık ağacı devasa;
PyInstaller her `.dll`/`.pyd` dosyasını analiz etmeye çalışıyor.

**İkinci plan:** venv klasörünü olduğu gibi kopyalayıp yanına küçük bir
başlatıcı koymak.

**Bu da başarısız — ve sebebi öğretici:** Paketlemeye başlamadan önce
kontrol edildi ve şu bulundu:

```
sys.base_prefix: C:\Program Files\WindowsApps\PythonSoftwareFoundation.Python.3.11...
os.__file__    : C:\Program Files\WindowsApps\...\Lib\os.py
```

**venv standart kütüphaneyi içermiyor** — onu sistemdeki Python'dan alıyor.
Bu makinede sistem Python'u **Microsoft Store sürümü**, ki yeniden
dağıtılamaz ve `WindowsApps` altında korumalı.

**Üçüncü ve başarılı plan:** python.org'un **gömülü (embeddable) Python**
dağıtımı (11 MB, taşınabilir, dağıtılabilir) indirilir, venv'in
`site-packages`'ı oraya kopyalanır, PyInstaller ile yalnızca **8,5 MB'lık
başlatıcı** derlenir — saniyeler sürer.

**Öğrenilen:** Bir yaklaşımın neden çalışmadığını anlamak, çalışan bir
alternatif bulmanın ön koşuludur. venv'i körlemesine kopyalayıp "neden
çalışmıyor" diye uğraşmak yerine, önce `sys.base_prefix` kontrol edildi.

### C.5 `trimesh.contains()` — kullanılamadı

**Amaç:** Tümörün hangi lobun içinde olduğunu bulmak. Doğal yöntem: nokta-
mesh içindelik testi (`trimesh.contains`).

**Engel:** Bu fonksiyon `rtree` paketini gerektiriyor; kurulu değildi.

**Karar:** Yeni bağımlılık **eklenmedi**. Sebep: paketleme aşaması yaklaşıyordu
ve her yeni bağımlılık dağıtım boyutunu ve kırılma riskini artırıyor.

**Yerine:** Sınırlayıcı kutu (bounding box) + merkez mesafesi. Loblar
dışbükeye yakın olduğu için pratikte yeterli sonuç veriyor.

**Dürüst sınır:** Tümör tam lob sınırındaysa bu yöntem yanılabilir. Çıktıda
belirsizlik varsa "(en yakın)" eki gösteriliyor.

### C.6 `QWebEngineView.grab()` — güvenilmez çıktı

**Amaç:** 3B sahnenin ekran görüntüsünü rapora koymak.

**İlk yöntem:** Qt'nin `grab()` metodu.

**Sorun:** WebGL içeriğinde boş/siyah dönebiliyor — çünkü GPU'da render edilen
içerik Qt'nin widget tamponunda olmayabilir.

**Yerine:** Doğrudan canvas'tan:

```javascript
window.captureScene = function () {
  renderer.render(scene, camera);
  return renderer.domElement.toDataURL('image/png');
};
```

**İki ek kazanç:**
- **Tam çözünürlük** (2051 × 1167) — panel boyutundan bağımsız
- Güvenilir

**İnce nokta:** `renderer.render()` okumadan hemen önce çağrılmalı.
`preserveDrawingBuffer` varsayılan olarak kapalı; çizim tamponu aynı kare
içinde okunmazsa temizlenmiş oluyor ve **boş PNG** çıkıyor.

### C.7 Paket küçültme için kütüphane silme — denendi, vazgeçildi

**Durum:** CPU paketi 3,0 GB; GitHub release sınırı 2 GB.

**Deneme:** Gereksiz görünen büyük paketleri silmek —
`itk` (672 MB), `pyarrow` (82 MB), `mlflow` (48 MB), `transformers` (57 MB).
Toplam ~860 MB kazanç olurdu.

**Ölçüm:** Silmeden önce **gerçekten kullanılıp kullanılmadıkları ölçüldü** —
uygulama ve TotalSegmentator import edilip `sys.modules` incelendi:

```
itk            YÜKLENDİ
pyarrow        YÜKLENDİ
mlflow         YÜKLENDİ
transformers   YÜKLENDİ
```

**Hepsi** TotalSegmentator zinciri tarafından import ediliyordu.

**Karar: silinmedi.** Bu kararın arkasında somut bir ders var: daha önce
paketleme betiğinde temizlik listesine `test`/`testing` konulmuştu ve bunlar
`torch.testing`, `numpy.testing` gibi **gerçek alt modülleri** silip paketi
bozmuştu (`ModuleNotFoundError`).

**Yerine:** Sıkıştırma. 3,0 GB → **819 MB**. Hiçbir şey silmeden sorun çözüldü.

**Öğrenilen:** "Gereksiz görünüyor" bir silme gerekçesi değildir. Ölçün.

### C.8 Yapı denetim panelinin Unity içinde olması — taşındı

Unity sürümünde yapı görünürlük/saydamlık denetimi Unity sahnesi **içinde**
bir UI paneliydi. Three.js'e geçerken bu, Python tarafına taşındı.

**Gerekçe:** Denetimlerin Qt panelinde olması hem görsel tutarlılık sağlıyor
(tek tema), hem de ölçümler ve rapor gibi diğer Python tarafı özelliklerle
aynı yerde toplanıyor. JavaScript tarafı yalnızca bir **API** sunuyor.

### C.9 CDN'den Three.js — çalışmazdı

Three.js dokümantasyonunun önerdiği standart yöntem:

```html
<script type="importmap">{"imports": {"three": "https://unpkg.com/three@0.160.1/..."}}</script>
```

**Ölçüldü:** Chromium 83'te `HTMLScriptElement.supports` fonksiyonu **tanımsız**
— import map hiç desteklenmiyor.

**Yerine:** Kütüphane indirilip `vendor/` altına konuldu, bare specifier'lar
göreli yola çevrildi.

**Ek kazanç:** Uygulama **internetsiz** çalışıyor. Hastane ortamı düşünülürse
bu bir kayıp değil, kazanç.

---

## D. Ölçülen Sonuçlar

Bu bölümdeki değerlerin tamamı gerçek çalıştırmalardan alınmıştır.

### D.1 Model

| | |
|---|---|
| Mimari | 3B U-Net (MONAI), 5 seviye |
| Parametre sayısı | **4.806.481** (~4,8 M) |
| Giriş | 1 kanal, 96³ patch |
| Çıkış | 2 sınıf (arka plan, tümör) |
| Checkpoint | 18,4 MB |
| Veri seti | Task06_Lung, **63 etiketli hasta** |
| Eğitim/doğrulama | %80 / %20 (`random_state=42`) |

### D.2 Başarım — doğrulama Dice skoru

> Bu değer savunma hazırlığı sırasında **yeniden ölçülmüştür**; eğitim
> sırasındaki skor checkpoint'e kaydedilmemişti (bkz. §F.1). Ölçüm, eğitimdeki
> ile aynı ayrım kullanılarak yapıldı (`test_size=0.2, random_state=42`).

| | |
|---|---|
| **Doğrulama Dice** | **0,283** |
| Hasta sayısı | 13 |
| Ölçüm süresi | 79 sn (RTX 4070) |

**Bu skor düşüktür ve olduğu gibi raporlanmaktadır.** Literatürde Task06_Lung
için tipik olarak 0,5–0,7 bandı bildirilir.

#### Hata örüntüsü — sistematik az-tahmin

Skorun neden düşük olduğu, hasta bazında tahmin/gerçek voxel oranlarına
bakılarak analiz edildi:

| Bulgu | Değer |
|---|---|
| Tahminin gerçekten **az** olduğu hasta | **11 / 13** |
| Tahminin fazla olduğu hasta | 2 / 13 |
| Hiç tümör bulunamayan hasta | 1 / 13 |
| Toplam gerçek tümör voxel'i | 249.577 |
| Toplam tahmin edilen voxel | 76.036 |
| **Tahmin / gerçek oranı** | **0,305** |

Büyük tümörlerde bile aynı eğilim sürüyor:

| Gerçek voxel | Tahmin | Oran |
|---|---|---|
| 60.919 | 1.006 | 0,02 |
| 59.744 | 23.774 | 0,40 |
| 42.321 | 17.370 | 0,41 |
| 39.131 | 10.735 | 0,27 |

Yani sorun rastgele hata değil, **tek yönlü bir eğilim**: model tümörü
buluyor ama sınırlarını fazla dar çiziyor; bazı vakalarda hiç bulamıyor.

#### Olası sebepler

1. **Sınıf dengesizliği hâlâ baskın.** Tümör hacmin binde birinden küçük.
   `pos=2, neg=1` örnekleme ve `DiceCELoss` bunu hafifletiyor ama yetmiyor —
   model "emin olmadıkça tümör deme" davranışını öğrenmiş durumda
2. **Veri azlığı.** 63 hastanın 50'si eğitimde. 3B segmentasyon için bu az
3. **Eğitim yetersizliği.** 100 epoch, sabit öğrenme oranı (1e-4), öğrenme
   oranı zamanlaması (scheduler) yok
4. **Dice kaybının küçük yapılardaki zayıflığı.** Küçük hedeflerde gradyan
   sinyali zayıf kalır

#### İyileştirme yolları (denenmedi, öncelik sırasıyla)

| Yöntem | Beklenen etki |
|---|---|
| **Tversky / Focal Tversky kaybı** | Yanlış negatifi yanlış pozitiften daha ağır cezalandırır — tam olarak bu hata örüntüsüne yönelik |
| **Karar eşiğini düşürmek** | `argmax` yerine `P(tümör) > 0,3` gibi bir eşik; kod değişikliği birkaç satır, eğitim gerektirmez |
| `pos` oranını artırmak (2 → 4) | Tümörlü bölgelerden daha sık örnekleme |
| Öğrenme oranı zamanlaması + daha uzun eğitim | Standart iyileştirme |
| Daha fazla veri / güçlü augmentasyon | Temel çözüm ama maliyetli |

İkinci madde savunmaya kadar denenebilecek en hızlı iyileştirmedir.

> **Not:** Bu ölçüm **ham model çıktısı** üzerinedir. Uygulamada ayrıca
> `postprocess_tumor_mask` çalışır (akciğer dışı eleme + küçük bileşen eleme).
> Bu adım yanlış pozitifleri azaltır, dolayısıyla uygulamadaki pratik sonuç
> bu skordan farklı olabilir — ancak az-tahmin sorununu düzeltmez.

### D.3 Uçtan uca başarım

Ölçüm makinesi: NVIDIA RTX 4070 Laptop (8 GB VRAM), 32 GB RAM, 24 fiziksel
çekirdek. Girdi: `lung_003`, 512 × 512 × 288 voxel, 94 MB.

| Aşama | Süre |
|---|---|
| TotalSegmentator `total` | 123 sn |
| TotalSegmentator `lung_vessels` | 77 sn |
| Tümör tahmini + mesh üretimi | 47 sn |
| **Toplam** | **248 sn (~4 dk)** |

| Kaynak | Tepe kullanım |
|---|---|
| **RAM** | **13,64 GB** (süreç ağacı) |
| **VRAM** | **1,33 GB** |

RAM değeri sistem gereksinimini belirledi: minimum **16 GB**. Bu, hastane
bilgisayarları için gerçek bir kısıttır ve belgelerde açıkça uyarı olarak yer
alır.

VRAM'in düşük olması (1,33 GB) önemli bir bulgu: pahalı bir ekran kartı
gerekmiyor, 4 GB'lık bir kart fazlasıyla yeterli.

### D.4 Optimizasyon kazanımları

| Optimizasyon | Ölçülen etki |
|---|---|
| `torch.cuda.empty_cache()` | Rezerve bellek **648 MB → 0 MB** |
| Analiz sırasında render duraklatma | Sistem donması ortadan kalktı |
| CPU-only torch ailesi | Paket **6,9 GB → 3,0 GB** |
| ZIP sıkıştırma | **3,0 GB → 819 MB** |
| Model yeniden kullanımı | İkinci hastada 18 MB disk okuma + GPU transferi yok |
| Convex hull ile çap | O(n²) tam aramadan kurtulma |
| Tembel yükleme | Açılışta 69 MB `.glb` indirilmiyor |

### D.5 Proje büyüklüğü

| | |
|---|---|
| Python | **4.614 satır** (26 dosya) |
| JavaScript (görüntüleyici) | 460 satır |
| Vendor (Three.js) | 1,3 MB |
| Git commit | 26 |
| Dağıtım paketi | 819 MB (ZIP) / 3,0 GB (açık) |

---

## E. Hata Bulma Metodolojisi

Savunmada "nasıl çalıştınız" sorulursa, aşağıdaki yaklaşım projenin en
tutarlı yanıdır: **tahmin etmek yerine ölçmek.**

### E.1 Örnek: GPU donması

**Belirti:** Analiz sonrası arayüz kilitleniyor, ekran kartı resetlenince
düzeliyor.

**Tahmin edilebilirdi:** "Bellek sızıntısı olabilir."

**Bunun yerine ölçüldü:**

```
Çıkarım sırasında   → ayrılmış 648 MB | rezerve 648 MB
Tensörler silindi   → ayrılmış   0 MB | rezerve 648 MB   ← düşmüyor
empty_cache sonrası → ayrılmış   0 MB | rezerve   0 MB
```

Bu üç satır hem kök nedeni (PyTorch caching allocator belleği sürücüye iade
etmiyor) hem de çözümü (`empty_cache()`) kesinleştirdi.

**Devamı:** Düzeltmeden sonra donma **devam etti**. Demek ki ikinci bir sebep
vardı: analiz **sırasında** Three.js aynı GPU'da render etmeye devam ediyordu.
İki ağır iş ekran kartını paylaşamıyordu. Render duraklatma eklendi.

### E.2 Örnek: "exe çalışmıyor"

**Belirti:** Exe'ye çift tıklanıyor, imleç yükleniyor, sonra hiçbir şey.

**Varsayılabilirdi:** "Paket bozuk."

**Bunun yerine süreçler incelendi:**

```
PID 17084 [pythonw] konum=(-7,-7) boyut=1721x1033 görünür=True
```

Uygulama **çalışıyordu**. Sorun paketleme değil, **geri bildirim eksikliğiydi**:
torch + Qt yüklenirken 14 saniye boyunca ekranda hiçbir şey olmuyordu.

**Çözüm:** Açılış ekranı (PyInstaller `--splash`), ana pencere gerçekten
belirene kadar açık kalıyor (`FindWindowW` ile izlenerek).

### E.3 Örnek: Türkçe Windows'ta kaybolan hata mesajı

Bu, **kendi eklediğimiz bir düzeltmenin yarattığı hatadır** ve dürüstçe
belgelenmiştir.

TotalSegmentator hatalarının görünmesi için `capture_output=True` eklenmişti.
Ancak `text=True` Windows'ta **sistem kodlamasını** kullanıyor (Türkçe
kurulumda cp1254). TotalSegmentator'ın çıktısındaki bazı baytlar çözülemeyip
okuma iş parçacığını düşürüyordu.

**Ölçüldü:**

| | `result.stdout` |
|---|---|
| Eski (encoding belirtilmemiş) | **`None`** |
| Yeni (`utf-8` + `replace`) | `'ilerleme: ??? 50%'` |

Yani TotalSegmentator gerçekten başarısız olsaydı kullanıcı "çıkış kodu 1"
görüp **hiçbir detay göremeyecekti** — hatayı göstermek için eklenen yakalama
tam da hata anında işe yaramıyordu.

**Nasıl bulundu:** Sistem gereksinimlerini ölçmek için gerçek bir analiz
çalıştırılırken ortaya çıktı. Birim testlerin yakalayamayacağı türden bir
hata; **uçtan uca çalıştırma** gerekiyordu.

### E.4 Genel ilke

| Yaklaşım | Örnek |
|---|---|
| Önce ölç, sonra değiştir | Chromium 83 özellik tablosu; paket kullanım analizi |
| Doğrulamayı otomatikleştir | Paketleme sonunda `torch.ops.torchvision.nms` ABI kontrolü |
| Her düzeltmeyi doğrula | Encoding düzeltmesi, hatayı birebir yeniden üretip test edildi |
| Çalışan şeyi bozmadan ilerle | Her özellik ayrı commit; geri dönüş noktaları |

---

## F. Dürüst Sınırlar

Savunmada bu başlığın kendisi güçlü bir duruştur: sınırları bilmek, onları
gizlemeye çalışmaktan iyidir.

### F.1 Eğitim metriği kaydedilmemiş

`train.py` en iyi Dice skorunu ekrana yazıyor ama **checkpoint'e kaydetmiyor**:

```python
torch.save(model.state_dict(), ckpt_path)   # yalnızca ağırlıklar
```

Sonuç: eğitimin hangi Dice skoruyla bittiği kayıt altında değil. Savunma için
doğrulama seti üzerinde **yeniden ölçüldü** (§D.2).

**Olması gereken:** `torch.save({"state_dict": ..., "epoch": ..., "dice": ...})`

Bu, kolayca düzeltilebilecek bir eksikliktir ve bir sonraki sürümde
yapılmalıdır.

### F.2 Tek veri seti, tek merkez

Model yalnızca **Task06_Lung** (63 hasta) ile eğitildi. Farklı BT cihazları,
farklı çekim protokolleri ve farklı hasta popülasyonlarında başarımı
bilinmiyor. Klinik kullanım için çok merkezli doğrulama gerekir.

### F.3 Akciğer bağlam maskesi tanısal değil

`lung_context.py` basit HU eşikleme + bağlantılı bileşen analiziyle kaba bir
akciğer maskesi üretir. Bu, **yalnızca** son işlemede (akciğer dışı yanlış
pozitifleri elemek) ve görsel bağlam için kullanılır. Kodda ve belgelerde
böyle işaretlenmiştir.

### F.4 Lob tespiti yaklaşıktır

Sınırlayıcı kutu + merkez mesafesi yöntemi (§C.5). Tümör lob sınırındaysa
yanılabilir; bu durumda çıktıda "(en yakın)" eki görünür.

### F.5 Yalnızca Windows

Mac ve Linux paketleri üretilmedi. Paket içeriği tamamen Windows'a özel
(899 `.pyd`, 429 `.dll`, 29 `.exe`, 0 `.so`, 0 `.dylib`).

Kaynak kod taşınabilir ve bir kurulum betiği yazıldı
(`packaging/install_unix.sh`) — ancak **hiçbir platformda test edilemedi**,
belgesinde bu açıkça yazılıdır. Çapraz derleme mümkün değil; her platformda
fiziksel makine gerekiyor.

### F.6 CPU süresi ölçülmedi

CPU-only sürümde analiz süresi "10–30 dakika" olarak belirtiliyor — bu
**tahmindir**, ölçüm değil. GPU'suz bir makineye erişim olmadı.

### F.7 VR gerçek başlıkla test edilmedi

WebXR kodu yazıldı, `VRButton` oluşuyor ve `navigator.xr` erişilebiliyor —
ancak bağlı bir VR başlığı olmadığı için "ENTER VR" akışı denenmedi.

Ayrıca VR yalnızca **dış tarayıcıda** çalışır; QtWebEngine'in Chromium 83'ünde
WebXR API'si yoktur.

### F.8 Birim test yok

Projede otomatik test paketi bulunmuyor. Doğrulama, uçtan uca çalıştırma ve
ölçümle yapıldı. Üretim kalitesinde bir tıbbi yazılım için bu yeterli
değildir.

---

## G. Gelecek Çalışma

Öncelik sırasına göre:

1. **Eğitim metriğini checkpoint'e kaydet** (§F.1) — en kolay, en gerekli
2. **Çok merkezli doğrulama** — farklı cihaz/protokolle başarım ölçümü
3. **Tümör takibi** — aynı hastanın iki farklı tarihli BT'si karşılaştırılarak
   büyüme hızı hesaplama. Hacim ölçümü zaten var; eksik olan kayıt (registration)
4. **Birim testler** — özellikle `measurements.py` ve koordinat dönüşümleri
5. **Lob tespitini iyileştir** — `rtree` ekleyip gerçek nokta-içindelik testi
6. **Mac/Linux paketleri** — betik hazır, test ve paketleme gerekiyor
7. **Damar mesh kalitesi** — danışman tarafından "ekstra" olarak belirtildi;
   ince damarlar fazla keskin görünüyor

---

## H. Olası Jüri Soruları

### H.1 "Modelinizin başarımı ne? Dice skoru kaç?"

**Doğrulama Dice skoru 0,283** (13 hasta). Bu, literatürde Task06_Lung için
bildirilen 0,5–0,7 bandının altındadır ve bunu olduğu gibi raporluyoruz.

Önemli olan, skorun **neden** düşük olduğunu bilmektir. Hasta bazında analiz
edildiğinde net bir örüntü çıkıyor: 13 hastanın 11'inde model **az tahmin**
ediyor; toplam tahmin/gerçek voxel oranı 0,305. Yani model tümörü buluyor ama
sınırlarını dar çiziyor.

Bu, rastgele bir hata değil tek yönlü bir eğilim olduğu için **hedefli olarak
düzeltilebilir**: Tversky kaybı (yanlış negatifi daha ağır cezalandırır) veya
karar eşiğinin düşürülmesi doğrudan bu örüntüye yöneliktir (§D.2).

Ayrıca bağlam: Task06_Lung zor bir veri setidir (küçük tümörler, belirsiz
sınırlar) ve elimizde yalnızca 50 eğitim hastası vardı.

### H.2 "Neden hazır bir model kullandınız? Kendi katkınız ne?"

TotalSegmentator **organ** segmentasyonu için kullanıldı (lob, hava yolu,
damar) — çünkü veri setimizde bu etiketler yok.

**Tümör tespiti kendi modelimizle yapılıyor** ve Task06_Lung ile sıfırdan
eğitildi.

Projenin özgün katkısı üç başlıkta:
1. Kendi eğittiğimiz tümör modeli
2. **İki ayrı kaynağın aynı koordinat uzayında birleştirilmesi** — teknik
   olarak en zor kısım buydu (§C.3)
3. Uçtan uca çalışan, dağıtılabilir bir ürün: DICOM'dan 3B görselleştirmeye,
   ölçüme ve PDF rapora

### H.3 "Neden Unity'den vazgeçtiniz? Zaman kaybı değil mi?"

Vazgeçildi çünkü kök neden aşılamazdı: PyQt5 = Qt 5.15 = Chromium 83, ve daha
yeni Qt5 WebEngine ticari lisanslı (§C.1).

Zaman kaybı oldu — bir hafta. Ama kazanım da var: o süreçte Chromium 83'ün
kısıtları **ölçülerek** öğrenildi ve bu tablo Three.js entegrasyonunu ilk
denemede başarılı kıldı. Aynı tablo olmasaydı Three.js'in önerdiği CDN +
import map yöntemi de başarısız olacaktı.

Ayrıca Unity projesi silinmedi; ayrı bir teslimat olarak duruyor.

### H.4 "Bu uygulama klinik kullanıma hazır mı?"

**Hayır.** Gerekenler:

- Çok merkezli klinik doğrulama
- Tıbbi cihaz yazılımı düzenlemeleri (CE/FDA, Türkiye'de TİTCK)
- Birim ve entegrasyon testleri
- Kalite yönetim sistemi (ISO 13485 / IEC 62304)

Bu bir **araştırma ve görselleştirme aracı** prototipidir. Bu ifade
uygulamanın içinde, PDF raporunda ve tüm belgelerde yer alır:
*"Tanısal karar için hekim değerlendirmesi gereklidir."*

### H.5 "Hasta mahremiyetini nasıl ele aldınız?"

Üç seviyede:

1. **Mimari:** Masaüstü uygulaması; veri bilgisayardan çıkmıyor, sunucuya
   yüklenmiyor. İlk model indirmesi dışında çevrimdışı çalışıyor
2. **Araç:** `src/utils/dicom_io.py`, DICOM başlığındaki hassas alanları
   (`PatientName`, `PatientID`, `PatientBirthDate` …) denetler
3. **Veri:** Geliştirmede yalnızca kamuya açık, kimliksizleştirilmiş
   Task06_Lung kullanıldı

### H.6 "13,6 GB RAM çok değil mi? Hastane bilgisayarında çalışır mı?"

Ölçülmüş bir değerdir ve kaynağı nnU-Net'in kayan pencere çıkarımıdır.

**Dürüst cevap:** 8 GB RAM'li bir bilgisayarda analiz tamamlanır ama sistem
diske takas yapar ve çok yavaşlar. Bu, belgelerde açık uyarı olarak yer alır.

Azaltma yolları var ve denenmedi: TotalSegmentator'ın `--fast` modu veya
`-ms small` seçeneği belleği düşürür, karşılığında doğruluk azalır.

### H.7 "Neden 3B U-Net? 2B daha hızlı olmaz mıydı?"

Daha hızlı olurdu ama z eksenindeki bağlam kaybolurdu. Tek kesitte damar
kesiti ile küçük nodül birbirine çok benzer; ayırt edici bilgi komşu
kesitlerdedir (§B.1).

### H.8 "Saydamlık sorununu nasıl çözdünüz?"

Tek satırla, ama bulması zordu:

```javascript
if (m.transparent) { m.depthWrite = false; }
```

Yarı saydam loblar derinlik tamponuna yazarsa arkalarındaki damar ve tümör
**hiç çizilmiyor** — akciğer içi boş görünüyordu. Bu, uygulamanın tanısal
değerini doğrudan belirleyen bir ayardır.

### H.9 "Kodun bakımı nasıl yapılacak?"

- Her şey Git'te, 26 commit, her commit tek bir değişiklik ve gerekçesi
- `docs/MIMARI.md` — 17 bölümlük teknik dokümantasyon
- Kod içi yorumlar **ne** değil **neden** anlatıyor (örneğin
  `ThreadingTCPServer` seçiminin sebebi kodun yanında yazılı)
- Paketleme tek komut, doğrulama otomatik

### H.10 "En zorlandığınız kısım neydi?"

İki aday:

1. **Koordinat hizalaması** (§C.3) — tümör maskesinin TotalSegmentator
   çıktılarıyla aynı uzaya oturması. Çözüm, karmaşık bir ters dönüşüm
   mekanizmasıyla uğraşmak yerine **problemi tasarımla ortadan kaldırmak**
   oldu.

2. **Unity/Chromium 83** (§C.1) — en çok zaman alan. Buradaki ders, bir
   platformun kısıtlarını **projenin başında ölçmek** gerektiğidir.

---

## Sorumluluk Notu

Bu sistem otomatik segmentasyon ve derin öğrenme tabanlı tümör tahmini üretir.
Üretilen ölçümler ve görselleştirmeler **tanı aracı değildir**; hekim
değerlendirmesi gereklidir.
