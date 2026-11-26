# VOLA — Sistem Mimarisi ve Teknik Dokümantasyon

> Bu belge projenin tamamını anlatır: veri hattı, model, çıkarım, mesh üretimi,
> görselleştirme, arayüz, raporlama, paketleme ve yapılan optimizasyonlar.
> Ölçülen değerler gerçek çalıştırmalardan alınmıştır; tahmin olanlar açıkça
> belirtilmiştir.

**Kod büyüklüğü:** 3.861 satır Python (24 dosya) + 460 satır JavaScript
(görüntüleyici) + 1,3 MB vendor'lanmış Three.js

---

## İçindekiler

1. [Sistem mimarisi](#1-sistem-mimarisi)
2. [Veri katmanı](#2-veri-katmanı)
3. [Ön işleme hattı](#3-ön-işleme-hattı)
4. [Model](#4-model)
5. [Eğitim](#5-eğitim)
6. [Çıkarım hattı](#6-çıkarım-hattı)
7. [Organ segmentasyonu (TotalSegmentator)](#7-organ-segmentasyonu-totalsegmentator)
8. [Sahne birleştirme](#8-sahne-birleştirme)
9. [Mesh üretimi](#9-mesh-üretimi)
10. [3B görselleştirme](#10-3b-görselleştirme)
11. [Masaüstü arayüzü](#11-masaüstü-arayüzü)
12. [Ölçüm ve raporlama](#12-ölçüm-ve-raporlama)
13. [Paketleme ve dağıtım](#13-paketleme-ve-dağıtım)
14. [Optimizasyonlar](#14-optimizasyonlar)
15. [Çözülen kritik sorunlar](#15-çözülen-kritik-sorunlar)
16. [Kütüphane envanteri](#16-kütüphane-envanteri)
17. [Dosya referansı](#17-dosya-referansı)
18. [Lob segmentasyonu makullük denetimi](#18-lob-segmentasyonu-makullük-denetimi)
19. [Bronkopulmoner segmentler](#19-bronkopulmoner-segmentler)
20. [Tümör karar eşiği](#20-tümör-karar-eşiği)
21. [Histerezis eşikleme](#21-histerezis-eşikleme)
22. [Eksik lobun modellenmesi](#22-eksik-lobun-modellenmesi)
23. [Damar maskelerinin görüntüye oturtulması](#23-damar-maskelerinin-görüntüye-oturtulması)
24. [Arayüz yeniden düzenlemesi](#24-arayüz-yeniden-düzenlemesi)
25. [Başarım ölçümü](#25-başarım-ölçümü)

---

## 1. Sistem mimarisi

VOLA üç ayrı süreçten oluşur. Bu ayrım tesadüfi değil — her biri farklı bir
teknik kısıttan doğdu (ayrıntılar §15).

```
┌─────────────────────────────────────────────────────────────────────┐
│  SÜREÇ 1 — PyQt5 Masaüstü Uygulaması (ana süreç)                    │
│                                                                      │
│   ┌────────────┐  ┌─────────────┐  ┌──────────┐  ┌───────────────┐ │
│   │ İşlemler   │  │  Yapılar    │  │ 2B Kesit │  │ 3B Görünüm    │ │
│   │ paneli     │  │  paneli     │  │ paneli   │  │ (QWebEngine)  │ │
│   └────────────┘  └─────────────┘  └──────────┘  └───────┬───────┘ │
│                                                            │ HTTP    │
│   ┌──────────────────────────────────────────────┐        │ :8766   │
│   │ Worker (QThread) — ağır işler burada         │        │         │
│   │  · 3B U-Net çıkarımı                         │        │         │
│   │  · mesh üretimi                              │        │         │
│   │  · DICOM dönüştürme                          │        │         │
│   └───────────────────┬──────────────────────────┘        │         │
│                       │ subprocess                         │         │
│   ┌───────────────────▼──────────┐   ┌────────────────────▼──────┐ │
│   │ ThreadingTCPServer :8766     │   │  QWebEngineView            │ │
│   │  /            → viewer       │   │  (Chromium 83)             │ │
│   │  /model/*.glb → sahne        │   │                            │ │
│   └──────────────────────────────┘   └────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────┘
          │ subprocess                              │ yükler
          ▼                                         ▼
┌──────────────────────────┐          ┌──────────────────────────────┐
│ SÜREÇ 2 — TotalSegmentator│          │ SÜREÇ 3 — Three.js (WebGL)  │
│ (nnU-Net, ayrı Python)    │          │ vendor'lanmış r160           │
│  · total                  │          │  · GLTFLoader                │
│  · lung_vessels           │          │  · OrbitControls             │
└──────────────────────────┘          │  · RoomEnvironment (PMREM)   │
                                       └──────────────────────────────┘
```

**Neden üç süreç?**

| Süreç | Ayrı olma sebebi |
|---|---|
| TotalSegmentator | Kendi CLI'ı var, kendi model ağırlıklarını yönetiyor; ayrı süreçte çalışması GPU belleğinin süreç bitince işletim sistemine iade edilmesini de sağlıyor |
| Three.js / WebGL | 3B render için OpenGL bağlamı gerekiyor; QWebEngine bunu kendi süreçlerinde yönetiyor. Ayrıca Qt'nin kendi 3B çözümlerinden bağımsız, taşınabilir bir sahne formatı (.glb) kullanmayı sağlıyor |

**Neden `.glb` üzerinden iletişim?** Python tarafı mesh üretiyor, JavaScript
tarafı gösteriyor. Aralarındaki sözleşme tek bir dosya: `lung_scene.glb`.
Bu sayede iki taraf birbirinden tamamen bağımsız geliştirilebiliyor — nitekim
görüntüleme katmanı Unity'den Three.js'e taşındığında Python tarafında **tek
satır değişmedi**.

### Veri akışının tamamı

```
BT görüntüsü (.nii.gz veya DICOM klasörü)
   │
   ├─ DICOM ise ──► dicom2nifti / SimpleITK ──► .nii.gz          [io_tools]
   │
   ▼
┌──────────────────────────────────────────────────────────────┐
│ PARALEL İKİ KOL                                              │
│                                                               │
│ KOL A: Tümör tespiti (kendi eğittiğimiz model)               │
│   LoadImaged → Spacingd(1,1,1.5) → ScaleIntensityRanged      │
│   → sliding_window_inference(96³) → softmax → argmax          │
│   → scipy.zoom ile orijinal çözünürlüğe geri                 │
│                                                               │
│ KOL B: Organ segmentasyonu (TotalSegmentator)                │
│   task=total        → 5 akciğer lobu                          │
│   task=lung_vessels → hava yolu, arter, ven                   │
└──────────────────────────────────────────────────────────────┘
   │
   ▼  combine_full_scene.py — tek etiketli hacimde birleştir (1..9)
   │
   ▼  mesh_export.py — her etiket için marching cubes + Taubin
   │                    → .stl dosyaları
   ▼  trimesh — PBR materyal ata, alphaMode=BLEND
   │                    → lung_scene.glb  (tek dosya, ~70 MB)
   ▼
HTTP :8766/model/lung_scene.glb
   │
   ▼  Three.js GLTFLoader → sahne
   │
   ├──► ekranda etkileşimli 3B görünüm
   ├──► measurements.py — hacim / çap / lob
   └──► report.py — PDF rapor
```

---

## 2. Veri katmanı

### Veri seti

**Medical Segmentation Decathlon — Task06_Lung**
(`http://medicaldecathlon.com`)

- **63** etiketli BT hacmi (`imagesTr` + `labelsTr`)
- Ayrıca 32 **etiketsiz** hacim (`imagesTs`) — yarışmanın test bölümü,
  maskeleri yayınlanmıyor, bu yüzden eğitimde kullanılamaz
- Etiket şeması: `0` = arka plan, `1` = tümör
- Format: NIfTI (`.nii.gz`), sıkıştırılmış
- Tipik boyut: 512 × 512 × 250–300 voxel, ~90 MB/hasta

### `src/data/dataset.py`

`imagesTr` ve `labelsTr` klasörlerini dosya adına göre eşleştirip MONAI'nin
beklediği `{"image": yol, "label": yol}` sözlük listesini üretir.

```python
train_files, val_files = train_test_split(data_dicts, test_size=0.2, random_state=42)
```

- **%80 / %20** eğitim-doğrulama ayrımı, `random_state=42` ile tekrarlanabilir
- Etiketi olmayan görüntüler uyarı verilerek atlanır

**`CacheDataset` kullanımı — bir optimizasyon:**

```python
train_ds = CacheDataset(data=train_files, transform=train_tf, cache_rate=0.25, num_workers=2)
```

MONAI'nin `CacheDataset`'i, deterministik dönüşümleri (yükleme, resampling,
yoğunluk ölçekleme) **bir kez** hesaplayıp bellekte tutar. Rastgele
dönüşümler (crop, flip, rotate) her epoch'ta yeniden uygulanır.

`cache_rate=0.25` seçimi bilinçli: tüm veri seti önbelleğe alınsa RAM yetmez
(63 hasta × ~300 MB işlenmiş hacim). Dörtte biri önbellekte, gerisi diskten.

### `src/utils/dicom_io.py` — mahremiyet kontrolü

Gerçek hasta verisi geldiğinde ilk çalıştırılması gereken modül. DICOM
başlığındaki hassas alanları denetler:

```python
SENSITIVE_TAGS = ["PatientName", "PatientID", "PatientBirthDate",
                  "PatientAddress", "PatientTelephoneNumbers", "InstitutionName"]
```

Bu alanların dolu olması yasal/etik sorun demektir; veri kimliksizleştirilmiş
teslim alınmalı veya modele verilmeden önce temizlenmelidir.

### `src/io_tools/dicom_import.py` — format dönüştürücü

Hastaneden gelen veri neredeyse her zaman DICOM serisidir (klasör dolusu
`.dcm`). Çıkarım hattı ise NIfTI bekler.

| Girdi | Kullanılan kütüphane | Neden |
|---|---|---|
| Klasör (DICOM serisi) | `dicom2nifti` | Seri gruplama, dilim sıralama ve yönelim düzeltmesini kendisi yapar |
| Tek dosya (`.dcm`, `.nrrd`, `.mha`) | `SimpleITK` | Çok geniş format desteği |

İki ayrıntı önemliydi:

1. **Geçici klasöre yazıp taşıma.** `dicom2nifti` doğrudan hedef klasöre
   yazıyor; orada mevcut dosyalar varsa karışıyordu. Artık
   `tempfile.TemporaryDirectory()` içine yazılıp sonra taşınıyor.
2. **Dosya adlandırma.** `dicom2nifti` dosyayı DICOM'un *SeriesDescription*
   etiketinden adlandırır. Bu etiket boşsa `none.nii.gz` gibi anlamsız bir ad
   üretiyordu — artık kaynak klasör adına düşülüyor.

---

## 3. Ön işleme hattı

`src/data/preprocessing.py` — dört farklı transform zinciri tanımlar. Hepsi
MONAI'nin sözlük tabanlı (`...d` son ekli) transform'larını kullanır; bunlar
görüntü ve etiketi **birlikte** dönüştürür, böylece hizalama bozulmaz.

### Eğitim zinciri

```python
LoadImaged(keys=["image", "label"])
EnsureChannelFirstd(keys=["image", "label"])
Spacingd(pixdim=[1.0, 1.0, 1.5], mode=("bilinear", "nearest"))
ScaleIntensityRanged(a_min=-1000, a_max=400, b_min=0.0, b_max=1.0, clip=True)
CropForegroundd(source_key="image")
RandCropByPosNegLabeld(spatial_size=[96,96,96], pos=2, neg=1, num_samples=4)
RandFlipd(prob=0.5, spatial_axis=0)
RandRotate90d(prob=0.5, max_k=3)
ToTensord()
```

Her adımın gerekçesi:

| Adım | Neden |
|---|---|
| `Spacingd` | BT cihazları farklı voxel aralıklarıyla çeker. Model tutarlı bir fiziksel ölçek görmeli. **Görüntü için `bilinear`, etiket için `nearest`** — etikette ara değer üretmek yeni, sahte sınıflar yaratırdı |
| `ScaleIntensityRanged` | Hounsfield Unit değerleri −1000 (hava) ile +3000 (kemik) arasında. Akciğer penceresi **[−1000, 400]** seçildi: hava, parankim, damar ve tümör bu aralıkta; kemik kırpılıyor. Sinir ağları [0,1] aralığında daha kararlı öğrenir |
| `CropForegroundd` | BT hacminin kenarları genelde boş hava. Kırpmak hem belleği hem hesabı azaltır |
| `RandCropByPosNegLabeld` | **Sınıf dengesizliği çözümü.** Tümör, hacmin binde birinden küçük olabilir. Rastgele kırpılsa örneklerin neredeyse tamamı tümörsüz çıkardı. `pos=2, neg=1` → tümör içeren bölgelerden **2 kat** daha sık örnekleme |
| `RandFlipd` / `RandRotate90d` | Veri artırma. 63 hasta az; model ezberlemesin |

**`patch_size = [96, 96, 96]` seçimi:** Tam hacim (512×512×300) GPU belleğine
sığmaz. 96³ patch, 8 GB VRAM'e `batch_size=2` ile sığan ve bağlamı koruyan
bir denge.

### Çıkarım zincirleri — üç ayrı sürüm ve sebepleri

Bu, projenin en ince noktalarından biri:

| Fonksiyon | Fark | Kullanım |
|---|---|---|
| `get_val_transforms` | Etiket bekler, rastgelelik yok | Eğitim sırasında doğrulama |
| `get_inference_transforms` | **Etiket beklemez** | Kullanıcının yüklediği, doğru cevabı olmayan görüntü |
| `get_inference_transforms_full` | **`CropForegroundd` YOK** | Tam çözünürlüğe geri dönüş |

Üçüncüsünün varlık sebebi kritik: `CropForegroundd` görüntüyü içeriğe bağlı,
önceden bilinemeyen bir miktarda kırpar. Tahmini orijinal koordinat uzayına
geri döndürmek için MONAI'nin `Invertd` mekanizması gerekir — ki bu kırılgan
ve hata ayıklaması zordur.

Kırpmayı kaldırınca **tek değişiklik `Spacingd`'den kaynaklanan ölçek farkı**
kalıyor. Bu da basit bir oransal yeniden örneklemeyle (`scipy.ndimage.zoom`)
geri alınabiliyor:

```python
zoom_factors = [o / p for o, p in zip(orig_shape, prob.shape[1:])]
full_res_prob = np.stack([zoom(prob[c], zoom_factors, order=1) for c in range(prob.shape[0])])
```

Bu, **hizalama sorununu tasarımla ortadan kaldıran** bir karardır: tümör
maskesi TotalSegmentator çıktılarıyla aynı koordinat uzayına, karmaşık bir
ters dönüşüm zinciri olmadan oturur.

---

## 4. Model

`src/models/unet3d.py`

```python
UNet(
    spatial_dims=3,
    in_channels=1,
    out_channels=2,
    channels=[16, 32, 64, 128, 256],
    strides=[2, 2, 2, 2],
    num_res_units=2,
    norm=Norm.INSTANCE,
)
```

**Sıfırdan yazmak yerine MONAI'nin `UNet`'i kullanıldı** — literatürdeki
referans mimariyle birebir uyumlu, test edilmiş ve config üzerinden
parametrelenebilir.

| Parametre | Değer | Gerekçe |
|---|---|---|
| `spatial_dims=3` | 3B | Tümör hacimsel bir yapı; dilim dilim (2B) işlemek z eksenindeki bağlamı kaybettirir |
| `in_channels=1` | tek kanal | BT tek yoğunluk değeri üretir (MR'daki gibi çok sekanslı değil) |
| `out_channels=2` | arka plan + tümör | İkili segmentasyon |
| `channels` | 16→256 | 5 seviyeli encoder; her seviyede kanal 2 katına çıkar, çözünürlük yarılanır |
| `num_res_units=2` | residual | Artık bağlantılar derin ağda gradyan akışını iyileştirir |
| **`norm=INSTANCE`** | instance norm | **`batch_size=2` olduğu için.** Batch normalization küçük batch'lerde gürültülü istatistik üretir; instance norm her örneği kendi içinde normalize eder, batch boyutundan bağımsızdır |

`out_channels=2` şu an ikili. `config.yaml` içinde ileride 4 sınıfa (akciğer /
hava yolu / damar / tümör) çıkarılması için hazırlanmış bir bölüm var, ancak
o model **eğitilmedi** — organ segmentasyonu TotalSegmentator'a devredildi
(§7'deki gerekçe).

---

## 5. Eğitim

`src/training/train.py` — `python -m src.training.train`

### Kayıp fonksiyonu

```python
loss_fn = DiceCELoss(to_onehot_y=True, softmax=True)
```

**Dice + Cross Entropy birleşimi.** İkisinin birlikte kullanılması standart
bir seçimdir çünkü tek başlarına eksik kalırlar:

- **Cross Entropy** voxel bazlı doğruluğu ölçer, ama aşırı dengesiz sınıflarda
  "her şeye arka plan de" diyerek yüksek skor alabilir
- **Dice** örtüşme oranını ölçer, dengesizliğe dayanıklıdır, ama tek başına
  gradyan davranışı kararsız olabilir

### Optimizasyon

| Ayar | Değer |
|---|---|
| Optimizer | Adam |
| Öğrenme oranı | 1e-4 |
| Batch boyutu | 2 |
| Epoch | 100 |
| Doğrulama aralığı | 5 epoch |

### Doğrulama — kayan pencere

```python
val_outputs = sliding_window_inference(val_images, patch_size, sw_batch_size=1, predictor=model)
```

Eğitim 96³ patch'lerle yapılır ama doğrulama **tüm hacim** üzerinde olmalı.
`sliding_window_inference` hacmi örtüşen patch'lere böler, her birini modelden
geçirir ve çıktıları birleştirir.

```python
dice_metric = DiceMetric(include_background=False, reduction="mean")
```

`include_background=False` önemli: arka plan hacmin %99'undan fazlasını
kaplar; dahil edilseydi Dice skoru yanıltıcı biçimde 0,99 civarında çıkardı.

### Checkpoint

Yalnızca **en iyi doğrulama Dice skorunu** veren model kaydedilir
(`outputs/checkpoints/best_model.pth`, 18,4 MB). Son epoch'un modeli değil —
aşırı öğrenme (overfitting) durumunda son model en iyisi olmayabilir.

---

## 6. Çıkarım hattı

`src/inference/predict_and_visualize.py` — dört farklı çıkarım fonksiyonu
içerir, her biri farklı bir tüketici için:

| Fonksiyon | Döndürdüğü | Kullanan |
|---|---|---|
| `predict_single_patient` | maske + spacing + görüntü | CLI (geliştirme) |
| `predict_from_filepath` | maske + spacing + görüntü + model | Genel amaçlı |
| `predict_with_probability` | **olasılık haritası** (0–1 sürekli) | 2B kesit ısı haritası |
| `predict_full_resolution` | **orijinal çözünürlükte maske** | 3B sahne birleştirme |

`predict_with_probability` neden ayrı: kesin maske yerine `softmax` çıktısını
döndürür. Isı haritası çizerken "model burada %60 emin" bilgisi, ikili
maskeden çok daha zengindir.

### Model yeniden kullanımı — bir optimizasyon

Tüm fonksiyonlar `model=None` parametresi alır ve modeli geri döndürür:

```python
def predict_from_filepath(cfg, image_path, device, model=None):
    if model is None:
        model = build_model(cfg, device)
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    ...
    return tumor_mask, tuple(spacing), image_np, model
```

Arayüz bu modeli `self.model` içinde saklar. İkinci hastada model diskten
yeniden yüklenmez — 18 MB dosya okuma ve GPU'ya taşıma adımı atlanır.

### Son işleme — `postprocess_tumor_mask`

Ham model çıktısı doğrudan kullanılmaz:

```python
def postprocess_tumor_mask(tumor_mask, lung_mask, min_component_size=20):
    tumor_mask[~lung_mask] = 0                    # 1) akciğer dışını ele
    labeled, num = ndimage.label(tumor_mask)      # 2) bağlantılı bileşenler
    for i, size in enumerate(sizes):
        if size < min_component_size:
            tumor_mask[labeled == (i + 1)] = 0    #    küçük gürültüyü ele
    return tumor_mask
```

1. **Akciğer dışı eleme** — en büyük kazanç. Model bazen kaburga, karaciğer
   veya vücut dışında yanlış pozitif üretiyor. Anatomik olarak imkânsız
   olanları elemek basit ve etkili
2. **Küçük bileşen eleme** — 20 voxel'den küçük adacıklar gürültüdür

### `lung_context.py` — kaba akciğer maskesi

Gerçek bir akciğer segmentasyon modeli yok; bu modül **yalnızca son işleme ve
görsel bağlam için** basit görüntü işlemeyle akciğer bölgesi çıkarır:

1. HU eşiği (−500) ile düşük yoğunluklu (havalı) voxelleri seç
2. Bağlantılı bileşenleri etiketle
3. **Hacmin 8 köşesine değen bileşenler = vücut dışı hava** → ele
4. Kalan en büyük 2 bileşen = sol ve sağ akciğer
5. `binary_fill_holes` ile delikleri doldur

Üçüncü adım işin püf noktası: hem vücut dışındaki hava hem akciğer içindeki
hava düşük yoğunluklu. İkisini ayırmak için "BT hacminin köşeleri boşluktur"
varsayımı kullanılıyor.

> Bu maske **tanısal değildir**, kod içinde de böyle belgelenmiştir.

---

## 7. Organ segmentasyonu (TotalSegmentator)

Akciğer lobları, hava yolu, arter ve ven kendi modelimizle değil,
**TotalSegmentator** ile segmente edilir.

**Neden kendi modelimizi eğitmedik?** Elimizdeki veri setinde (Task06_Lung)
yalnızca tümör etiketi var — lob/damar etiketi yok. Onları eğitmek için ayrı
etiketli veri toplamak gerekirdi. TotalSegmentator ise 100'den fazla anatomik
yapı için önceden eğitilmiş, yayınlanmış ve doğrulanmış bir nnU-Net modelidir.

### Çalıştırma

```python
totalseg = [sys.executable, "-m", "totalsegmentator.bin.TotalSegmentator"]
for task in ("total", "lung_vessels"):
    subprocess.run(totalseg + ["-i", filepath, "-o", totalseg_dir, "-ta", task], ...)
```

| Görev | Üretilen | Süre (RTX 4070) |
|---|---|---|
| `total` | 5 akciğer lobu (+ ~100 organ) | 123 sn |
| `lung_vessels` | `lung_airways`, `lung_arteries`, `lung_veins` | 77 sn |

**Modül olarak çağrılıyor, `.exe` olarak değil.** Sebebi paketlemeyle ilgili
ve §15.6'da anlatılıyor.

Model ağırlıkları ilk çalıştırmada indirilir (`~/.totalsegmentator`, **1,6 GB**)
ve kalıcı olarak saklanır.

---

## 8. Sahne birleştirme

`src/visualization/combine_full_scene.py` — iki koldan gelen maskeleri tek bir
etiketli hacimde toplar.

```python
combined = np.zeros(ref_shape, dtype=np.uint8)
for i, (name, fname) in enumerate(totalseg_files.items(), start=1):
    mask = nib.load(...).get_fdata().astype(bool)
    combined[mask] = i          # 1..8
combined[tumor_mask == 1] = 9   # tümör en son → en üstte
```

| Etiket | Yapı | Renk (RGB) | Saydamlık |
|---|---|---|---|
| 1 | Sol üst lob | (0.85, 0.22, 0.18) | 0.20 |
| 2 | Sol alt lob | (0.62, 0.28, 0.82) | 0.20 |
| 3 | Sağ üst lob | (0.26, 0.72, 0.36) | 0.20 |
| 4 | Sağ orta lob | (0.88, 0.56, 0.14) | 0.20 |
| 5 | Sağ alt lob | (0.22, 0.52, 0.82) | 0.20 |
| 6 | Hava yolu | (1.00, 1.00, 1.00) | 0.70 |
| 7 | Arter | (0.16, 0.38, 0.90) | 0.70 |
| 8 | Ven | (0.86, 0.11, 0.14) | 0.70 |
| 9 | **Tümör** | (1.00, 0.00, 0.00) | **1.00** |

**Yazma sırası anlamlıdır:** tümör en son yazılır, böylece bir voxel hem loba
hem tümöre aitse tümör kazanır. Loblar %20 saydam, damarlar %70, tümör tam
opak — bu hiyerarşi tümörü görsel olarak öne çıkarır.

Boyut uyuşmazlığı kontrolü var: bir maske referans şekle uymuyorsa atlanır ve
uyarı verilir (sessizce bozuk sahne üretmek yerine).

---

## 9. Mesh üretimi

`src/visualization/mesh_export.py`

### Voxel → yüzey

```python
verts, faces, normals, _ = measure.marching_cubes(binary_mask, level=0.5, spacing=spacing)
```

**Marching Cubes** (scikit-image), 3B ikili maskeden üçgen yüzey çıkarır.
`spacing` parametresi kritik: voxel indeksleri yerine **milimetre** cinsinden
koordinat üretir, böylece mesh gerçek fiziksel ölçekte olur ve ölçümler
(hacim, çap) doğrudan mm cinsinden okunabilir.

### Yumuşatma — iki aşamalı

```python
mesh = mesh.smooth_taubin(n_iter=60, pass_band=0.05)   # ana yumuşatma
mesh = mesh.smooth(n_iter=20, relaxation_factor=0.1)   # ince geçiş
```

**Taubin yumuşatma neden Laplacian yerine?** Klasik Laplacian yumuşatma her
yinelemede hacmi küçültür (shrinkage). Damar ve hava yolu gibi ince yapılarda
bu, yapının tamamen kaybolmasına yol açar. Taubin, büzülmeyi telafi eden iki
aşamalı bir filtredir — hacmi korur.

### glTF dışa aktarımı

```python
material = trimesh.visual.material.PBRMaterial(
    baseColorFactor=[r, g, b, opacity],
    metallicFactor=0.0,
    roughnessFactor=0.6,
    alphaMode="BLEND" if opacity < 1.0 else "OPAQUE",
)
```

Üç ayrıntı:

1. **Vertex color değil, gerçek PBR materyali.** Vertex renkleri bazı
   içe aktarıcılarda güvenilir okunmuyor; materyal evrensel olarak doğru
   render edilir
2. **`alphaMode="BLEND"` zorunlu.** glTF standardında alfa değeri tek başına
   yetmez; `alphaMode` `OPAQUE` kalırsa çoğu içe aktarıcı saydamlığı yok sayar
3. `metallicFactor=0.0`, `roughnessFactor=0.6` — organik doku görünümü

Tüm yapılar `trimesh.Scene` içinde toplanıp **tek bir `.glb`** olarak yazılır
(~70 MB). Tek dosya olması, HTTP üzerinden tek istekle yüklenmesini sağlar.

---

## 10. 3B görselleştirme

`src/gui/threejs_viewer/index.html` — 460 satır, tek dosya.

### Neden Three.js (ve neden vendor'lanmış)

Ayrıntılı gerekçe §15.1'de. Özet: Unity WebGL, QtWebEngine'in Chromium 83
motorunda çalışmadı. Three.js r160 projeye **indirilerek** eklendi
(`vendor/`, 1,3 MB) — CDN kullanılmadı çünkü:

- Chromium 83 **import map desteklemiyor**, CDN'den bare specifier
  (`from "three"`) çözülemez
- Uygulamanın **internetsiz** çalışması gerekiyor

Bare specifier'lar indirme sırasında göreli yola çevrildi:
`from 'three'` → `from '../../three.module.js'`

### Render kurulumu

```javascript
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
```

`setPixelRatio` üst sınırı **2** ile kapatıldı — yüksek DPI ekranlarda
gereksiz yere 3–4 kat piksel render edilmesini önler.

### Aydınlatma — `RoomEnvironment` + PMREM

```javascript
const pmrem = new THREE.PMREMGenerator(renderer);
scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
```

PBR materyallerin gerçekçi görünmesi ortam yansıma haritasına (environment map)
bağlıdır. Harici bir `.hdr` dosyası indirmek yerine Three.js'in
`RoomEnvironment`'ı prosedürel olarak üretiliyor — **sıfır ek indirme,
çevrimdışı çalışır**, stüdyo benzeri aydınlatma verir.

Buna ek olarak bir `HemisphereLight` + gölgeli key light + fill light.

### Saydamlıkta derinlik yazımı — kritik ayar

```javascript
if (m.transparent) {
    m.depthWrite = false;
}
```

Bu tek satır uygulamanın tanısal değerini belirliyor. Yarı saydam loblar
derinlik tamponuna yazarsa, arkalarındaki damar ve tümör **hiç çizilmez** —
akciğer içi boş görünür. `depthWrite = false` ile iç yapılar görünür hale
gelir.

### Kamera kadrajlama

```javascript
const size = box.getSize(new THREE.Vector3());
const halfV = size.y / 2;
const halfH = (size.x / 2) / camera.aspect;
const distance = (Math.max(halfV, halfH) / Math.tan(fov / 2)) * 1.15 + size.z / 2;
```

İlk sürüm sınırlayıcı **küre** kullanıyordu; akciğer gibi yassı yapılarda
küre çok büyük çıkıp modeli gereksiz küçük bırakıyordu. Kutunun gerçek en/boy
oranına geçilince model çerçeveyi dolduruyor.

### JavaScript ↔ Python köprüsü

Görüntüleyici `window` üzerinde bir API sunar; Python `runJavaScript` ile çağırır:

| Fonksiyon | İş |
|---|---|
| `loadScene(url)` | Yeni sahne yükle |
| `setStructureVisible(name, bool)` | Yapıyı göster/gizle |
| `setStructureOpacity(name, 0–1)` | Saydamlık |
| `setStructureColor(name, r, g, b)` | Renk |
| `setClipPlane(axis, t, flip)` | Kesit düzlemi |
| `setRenderingPaused(bool)` | Render döngüsünü duraklat |
| `captureScene()` | PNG data URL döndür |
| `getStructures()` | Sahnedeki yapı adları |

**Durum saklama.** Yapı ayarları JS tarafında `structureState` sözlüğünde
tutulur ve **her sahne yüklemesinden sonra yeniden uygulanır**:

```javascript
function applyStructureState() {
    for (const name in structureState) { ... }
}
```

Bu sayede Python'un çağrı sırası önemsizleşir — kullanıcı sahne yüklenmeden
önce bir ayar değiştirse bile kaybolmaz.

### Kesit düzlemi

```javascript
clipPlane.setFromNormalAndCoplanarPoint(normal, point);
mats[i].clippingPlanes = planes;
mats[i].side = active ? THREE.DoubleSide : THREE.FrontSide;
```

Kesme aktifken `DoubleSide` şart — aksi halde kesilen yüzeyin arka yüzleri
çizilmez ve yapı "boş kabuk" gibi görünür.

### VR (WebXR)

`?vr=1` parametresiyle açıldığında `VRButton` yüklenir. Uygulamanın içinde
etkinleştirilmez çünkü **Chromium 83'te WebXR API'si yok**.

Ölçek dönüşümü gerekiyordu: model milimetre ölçeğinde (~300 birim), VR'da
1 birim = 1 metre. Ölçeklenmezse kullanıcı 300 metrelik bir akciğerin içinde
kalırdı.

```javascript
currentModel.scale.setScalar(0.7 / maxDim);        // ~70 cm
currentModel.position.set(-center.x, 1.3 - center.y, -0.8 - center.z);
```

---

## 11. Masaüstü arayüzü

`src/gui/app.py` — 2.419 satır, projenin en büyük dosyası.

### Sınıf yapısı

| Sınıf | Görev |
|---|---|
| `Worker(QThread)` | Ağır işleri arayüzü dondurmadan çalıştırır |
| `SpinnerWidget` | Dönen yükleme göstergesi (`QPainter` ile çizilir) |
| `BusyDialog` | Modal bekleme penceresi |
| `SlicePanel(QFrame)` | Tek bir 2B kesit görünümü (matplotlib tabanlı) |
| `LungViewerApp(QMainWindow)` | Ana pencere, dock yönetimi, tüm iş akışı |

### Dock paneli mimarisi

Sayfalı yapı (yalnızca bir panel görünür) yerine **`QDockWidget`** kullanılır:

```python
self.setDockOptions(
    QMainWindow.AnimatedDocks | QMainWindow.AllowNestedDocks
    | QMainWindow.AllowTabbedDocks | QMainWindow.GroupedDragging
)
```

- Merkez: 3B görünüm (`QWebEngineView`)
- Sol: İşlemler · Sağ: Yapılar · Alt: 2B Kesitler

Tüm paneller sürüklenebilir, sekmeli yapılabilir, pencereden ayrılabilir.
Yerleşim `QSettings` ile kaydedilir:

```python
LAYOUT_VERSION = 5
if settings.value("layoutVersion", 0, type=int) != self.LAYOUT_VERSION:
    return  # kayıtlı düzeni yok say
```

`LAYOUT_VERSION` olmadan, varsayılan yerleşim değiştiğinde kullanıcının
kayıtlı eski düzeni yeni varsayılanı ezer ve değişiklikler hiç görünmezdi.

### İş parçacığı modeli

```python
class Worker(QThread):
    finished = pyqtSignal(object)
    error = pyqtSignal(str)

    def run(self):
        try:
            self.finished.emit(self.fn(*self.args))
        except Exception as e:
            self.error.emit(str(e))
```

**Kural:** Qt nesnelerine yalnızca ana iş parçacığından dokunulur. Worker
içinde sadece hesaplama yapılır, sonuç sinyalle ana iş parçacığına taşınır.

### 2B kesit paneli

`SlicePanel` — matplotlib `FigureCanvasQTAgg` üzerine kurulu, `eventFilter`
ile fare olayları yakalanır.

| Özellik | Not |
|---|---|
| Üç düzlem | Axial / Coronal / Sagittal |
| Araçlar | Gezinme, cetvel (mm), işaretleme |
| Görüntü ayarı | Kontrast, parlaklık, yakınlaştırma, döndürme |
| Isı haritası | `predict_with_probability` çıktısı bindirme |

**Coronal 180° düzeltmesi:** ham NIfTI eksen sırası nedeniyle coronal görünüm
doğal olarak ters geliyordu. Her seferinde elle düzeltmek yerine sabit bir
taban düzeltmesi tanımlandı:

```python
self.slice_base_rotation = {"axial": 0, "coronal": 180, "sagittal": 0}
```

Kullanıcının döndürme tuşu bu sabitin **üzerine** ekler, sıfırlamaz.

### Yerel HTTP sunucusu

```python
class ThreadedViewerServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True
```

İki route:
- `/` → `threejs_viewer/` klasörü
- `/model/<ad>` → `outputs/unity_export/` (yalnızca dosya adı; klasör dışına
  çıkış engelli)

`Cache-Control: no-store` — sahne yeniden üretildiğinde tarayıcı eski `.glb`'yi
göstermesin.

**`ThreadingTCPServer` zorunlu** (§15.3).

---

## 12. Ölçüm ve raporlama

### `src/analysis/measurements.py`

Üretilmiş `.stl` dosyalarından okur; segmentasyona hiç dokunmaz.

| Ölçüm | Yöntem |
|---|---|
| Hacim | `abs(mesh.volume)` — tüm gerçek odakların toplamı |
| En büyük çap | En büyük odağın convex hull'u üzerinde en uzak iki nokta |
| Konum | Tümör merkezinin hangi lobun sınırlayıcı kutusunda olduğu |
| Odak sayısı | Gürültü elendikten sonra kalan ayrık kütle sayısı |

Üç ince nokta:

1. **`abs()` şart.** `marching_cubes` yüzey normallerini ters üretiyor;
   `trimesh` hacmi **negatif** döndürüp `is_volume = False` diyor. Mutlak
   değer alınmazsa hacim 0 çıkıyordu
2. **Çap en büyük odaktan ölçülür.** Tüm mesh üzerinden ölçülünce iki ayrı
   odak arasındaki mesafe "tümör çapı" sanılıyordu (311 mm gibi anlamsız
   değerler)
3. **Convex hull optimizasyonu.** En uzak iki noktayı bulmak O(n²); binlerce
   vertex'te donar. En uzak nokta çifti her zaman convex hull üzerindedir —
   önce hull alınır, sonra tam arama yapılır

**Lob tespiti** `trimesh.contains()` kullanmaz; o `rtree` paketini gerektiriyor
ve kurulu değil. Yeni bağımlılık eklemek yerine sınırlayıcı kutu + merkez
mesafesi kullanılıyor (loblar dışbükeye yakın olduğu için pratikte yeterli).

### `src/analysis/report.py`

**Qt'nin kendi PDF motoru** (`QPdfWriter` + `QTextDocument`) — `reportlab`
gibi ek bağımlılık yok. PyQt5 zaten pakette olduğu için dağıtım boyutuna
sıfır ek yük.

Rapor HTML olarak kurulup tek çağrıyla PDF'e basılır. Yakalanan 3B görüntüler
`QTextDocument`'a kaynak olarak eklenir:

```python
document.addResource(QTextDocument.ImageResource, QUrl(f"scene{index}"), image)
```

İki düzen tuzağı çözüldü: `<img>` satır içi akınca bir sonraki başlığın üstüne
biniyordu (`<p>` bloğuna alındı); `QTextDocument` tablo hücrelerinde yüzde
genişlik uygulamıyor (sabit piksel verildi).

### Görüntü yakalama

```javascript
window.captureScene = function () {
  renderer.render(scene, camera);
  return renderer.domElement.toDataURL('image/png');
};
```

`QWebEngineView.grab()` **kullanılmıyor** — WebGL içeriğinde boş/siyah
dönebiliyor. Doğrudan canvas'tan alınıyor; ayrıca tam çözünürlük veriyor
(2051 × 1167, panel boyutundan bağımsız).

`renderer.render()` hemen öncesinde çağrılmalı: `preserveDrawingBuffer`
varsayılan olarak kapalı, çizim tamponu aynı kare içinde okunmazsa
temizlenmiş oluyor ve boş PNG çıkıyor.

---

## 13. Paketleme ve dağıtım

`packaging/build_package.py`

### Mimari

```
VOLA/
├── VOLA.exe              ← PyInstaller ile derlenmiş KÜÇÜK başlatıcı (8,5 MB)
├── python/               ← gömülü (embeddable) Python 3.11.9 + tüm paketler
│   ├── python.exe, pythonw.exe
│   ├── python311._pth    ← arama yolunu belirler
│   └── Lib/site-packages/
├── src/ configs/ assets/
└── outputs/checkpoints/best_model.pth
```

**Başlatıcı** (`packaging/launcher.py`) yanındaki `python/pythonw.exe`'yi
çalıştırır:

```python
process = subprocess.Popen([interpreter, "-m", "src.gui.app"], cwd=root,
                           creationflags=subprocess.CREATE_NO_WINDOW)
```

`._pth` dosyası gömülü Python'un arama yolunu belirler:

```
python311.zip
.
Lib\site-packages
..                 ← uygulama kökü; "-m src.gui.app" bunun sayesinde bulunur
import site        ← paketlerin .pth dosyaları işlensin (torch, numpy için şart)
```

### CPU / GPU varyantları

| Paket | Boyut (açık) | ZIP |
|---|---|---|
| GPU (CUDA) | 6,9 GB | 3,4 GB |
| **CPU-only** | **3,0 GB** | **819 MB** |

`--cpu` bayrağı torch ailesini CPU sürümüyle değiştirir ve **ABI uyumunu
doğrular**:

```python
"torch.ops.torchvision.nms;"     # ABI uyumsuzsa burada patlar
```

Bu doğrulama adımı, §15.5'teki hatanın tekrarlanmaması için eklendi.

---

## 14. Optimizasyonlar

Bu bölümdeki değerlerin tamamı **ölçülmüştür**.

### 14.1 GPU bellek yönetimi

**Sorun:** Analiz sonrası arayüz kilitleniyor, ekran kartı resetlenince
düzeliyordu.

**Ölçüm (RTX 4070 Laptop, 8 GB):**

```
Çıkarım sırasında   → ayrılmış 648 MB | rezerve 648 MB
Tensörler silindi   → ayrılmış   0 MB | rezerve 648 MB   ← düşmüyor
empty_cache sonrası → ayrılmış   0 MB | rezerve   0 MB
```

PyTorch'un caching allocator'ı belleği sürücüye iade etmiyor. Ardından
Three.js aynı GPU'dan bellek isteyince yer kalmıyordu.

**Çözüm — iki yönlü:**

```python
def _release_gpu_memory(self, context=""):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()
```

Analiz bitince (`try/finally` ile hata durumunda da) çağrılır. **Ve analiz
sırasında 3B render duraklatılır** — iki ağır iş aynı ekran kartını
paylaşamıyordu:

```javascript
window.setRenderingPaused = function (paused) {
  renderer.setAnimationLoop(paused ? null : renderLoop);
};
```

Gerçek çıktı: `GPU belleği serbest bırakıldı (2B kesit analizi): 1044 MB → 26 MB`

### 14.2 Model yeniden kullanımı

Model `self.model` içinde saklanır; ikinci hastada diskten yüklenmez.
18 MB okuma + GPU'ya taşıma adımı atlanır.

### 14.3 CacheDataset

Deterministik dönüşümler bir kez hesaplanır (`cache_rate=0.25`). Her epoch'ta
yeniden resampling yapılmaz.

### 14.4 Taubin yumuşatma

Laplacian yerine Taubin: hacim kaybı olmadan pürüzsüz yüzey. İnce damarlar
kaybolmuyor.

### 14.5 Convex hull ile çap ölçümü

O(n²) tam arama yerine önce convex hull. Binlerce vertex'te donmayı önler.

### 14.6 Tembel yükleme (lazy loading)

3B görüntüleyici uygulama açılışında değil, ilk gerekli olduğunda yüklenir.
69 MB'lık `.glb` gereksiz yere indirilmez.

### 14.7 Pixel ratio sınırı

`Math.min(window.devicePixelRatio, 2)` — yüksek DPI ekranlarda 3–4 kat fazla
piksel render edilmesini önler.

### 14.8 GPU kaynak temizliği (Three.js)

Sahne yenilenirken geometri, materyal, **materyal dokuları** ve
`renderer.renderLists` tek tek bırakılır. Yeni hasta yüklendikçe GPU belleği
birikmez.

### 14.9 Paket boyutu

| Adım | Kazanç |
|---|---|
| CPU-only torch ailesi | 6,9 GB → 3,0 GB |
| ZIP sıkıştırma | 3,0 GB → **819 MB** |

### 14.10 Ölçülen uçtan uca başarım

| Ölçüm | Değer | Koşul |
|---|---|---|
| Toplam analiz süresi | **248 sn** | RTX 4070 Laptop, 512×512×288 |
| ├ TotalSegmentator `total` | 123 sn | |
| ├ TotalSegmentator `lung_vessels` | 77 sn | |
| └ Tümör tahmini + mesh | 47 sn | |
| **Tepe RAM** | **13,64 GB** | süreç ağacı toplamı |
| **Tepe VRAM** | **1,33 GB** | |
| Uygulama açılışı | 10–14 sn | paketlenmiş sürüm |
| Boş uygulama belleği | 1,3 GB | |
| Minimum pencere | 1122 × 702 px | |

---

## 15. Çözülen kritik sorunlar

### 15.1 Unity WebGL çalışmadı → Three.js

3B görüntüleme önce Unity 6 WebGL ile yapıldı, PyQt5 içine gömülmeye çalışıldı
ve **bir hafta boyunca çalıştırılamadı**.

**Kök neden:** PyQt5'in açık kaynak sürümü Qt 5.15.2 ile gelir = **Chromium 83**.
Unity 6'nın ürettiği JavaScript, Chromium 85+ gerektiren mantıksal atama
operatörleri (`||=`, `??=`) kullanıyor. Daha yeni Qt5 WebEngine sürümleri
ticari lisanslı, yani PyQt5'i yükseltmek çözüm değildi.

**Ölçülen Chromium 83 kısıtları** (tahmin değil, çalıştırılarak test edildi):

| Özellik | Durum |
|---|---|
| import map | ❌ |
| `??=` / `\|\|=` | ❌ SyntaxError |
| `Array.at()` | ❌ |
| `String.replaceAll()` | ❌ |
| top-level `await` | ❌ |
| WebXR | ❌ |
| ES modules, `?.`, `??`, WebGL 2.0 | ✅ |

Three.js'e geçildi ve **ilk denemede çalıştı**.

### 15.2 `QWebEngineView.load()` sessizce düşüyor

`__init__` içinden çağrıldığında, Qt olay döngüsü henüz başlamadığı için istek
sessizce düşüyor (`loadFinished=False`, url boş) — panel bomboş kalıyordu.

Çözüm: yükleme `QTimer.singleShot(0, ...)` ile ertelenir.

### 15.3 Tek iş parçacıklı HTTP sunucusu kilitleniyor

`socketserver.TCPServer` tek iş parçacıklıdır. Tarayıcı ES module'leri ve
`.glb`'yi **paralel** bağlantılarla çekiyor; istekler kuyruğa girip zaman
aşımına uğruyor ve sayfa boş kalıyordu (`ConnectionAbortedError`).

Çözüm: `ThreadingTCPServer`.

### 15.4 Paketlemede `torch.testing` silindi

İlk paketleme betiğinde temizlik listesine `test`/`testing` konmuştu. Bunlar
`torch.testing` ve `numpy.testing` gibi **gerçek alt modülleri** sildi; paket
`ModuleNotFoundError` verdi.

Liste yalnızca `__pycache__` ve kök seviyedeki `pip`/`wheel`/`PyInstaller` ile
sınırlandı.

### 15.5 torchvision ABI uyumsuzluğu

CPU varyantı yapılırken **yalnızca torch** değiştiriliyordu. `torchvision` ve
`torchaudio`, torch'un C++ ABI'sine derlenmiş uzantılar içerir:

```
torch       2.13.0+cpu   ✅
torchvision 0.26.0+cu128 ❌
```

Sonuç: `RuntimeError: operator torchvision::nms does not exist`. Sinsi tarafı
**import başarılı oluyordu** — hata ancak çalışma anında ortaya çıkıyordu.

Çözüm: üçü birlikte değiştiriliyor **ve** paketleme sonunda ABI uyumu
doğrulanıyor (uyumsuzsa build durur).

### 15.6 Pakette TotalSegmentator bulunamıyor

`TotalSegmentator.exe` yalnızca `venv/Scripts` içinde. Paketleme yalnızca
`Lib/site-packages` kopyalıyor.

Kopyalamak da çözüm değildi: pip'in ürettiği bu `.exe` sarmalayıcılar içinde
venv'in **mutlak yolu** gömülü — taşındıklarında çalışmazlar.

Çözüm: modül olarak çağrılıyor
(`python -m totalsegmentator.bin.TotalSegmentator`).

### 15.7 Alt süreç çıktısı Türkçe Windows'ta kayboluyor

`subprocess.run(..., text=True)` Windows'ta **sistem kodlamasını** kullanır
(Türkçe kurulumda cp1254). TotalSegmentator'ın çıktısındaki bazı baytlar
(0x8e) çözülemeyip okuma iş parçacığını `UnicodeDecodeError` ile düşürüyordu.

**Ölçüldü:** eski davranışta `result.stdout` → `None`. Yani TotalSegmentator
gerçekten başarısız olsaydı kullanıcı "çıkış kodu 1" görüp **hiçbir detay
göremeyecekti** — hatayı göstermek için eklenen yakalama tam da hata anında
işe yaramıyordu.

Çözüm: `encoding="utf-8", errors="replace"`.

### 15.8 Beyaz başlık çubuğu

Qt stylesheet pencere **çerçevesini** boyayamaz; orası Windows'a aittir. Koyu
arayüzün üstünde parlak beyaz bir bant kalıyordu.

Çözüm: DWM'in immersive dark mode özniteliği (`DwmSetWindowAttribute`,
attribute 20 / 19).

### 15.9 Görev çubuğu simgesi

`SetCurrentProcessExplicitAppUserModelID` **QApplication'dan sonra**
çağrılıyordu; Windows süreci hâlâ `python.exe` ile aynı grupta sayıp onun
simgesini gösteriyordu. En başa alındı.

Ayrıca simge küçük boyutlarda okunmuyordu (logo ince çizgilerden oluşuyor) —
koyu yuvarlatılmış zemin eklendi ve alfa kanalı `MaxFilter` ile genişletilerek
çizgiler kalınlaştırıldı.

### 15.10 ZIP'te ters slash

.NET'in `CreateFromDirectory`'si Windows'ta yol ayracı olarak **ters slash**
yazıyor. ZIP standardı düz slash ister; böyle arşivler 7-Zip, WinRAR ve
Mac/Linux araçlarında klasör yapısını kaybedip tek dizine yığılabiliyor.

Arşivleyici düz slash üretecek şekilde elle yazıldı.

---

## 16. Kütüphane envanteri

### Derin öğrenme ve tıbbi görüntüleme

| Kütüphane | Kullanım |
|---|---|
| **PyTorch** | Ağ tanımı, eğitim, çıkarım |
| **MONAI** | Tıbbi görüntüleme transform'ları, `UNet`, `DiceCELoss`, `DiceMetric`, `sliding_window_inference`, `CacheDataset` |
| **TotalSegmentator** | Önceden eğitilmiş nnU-Net; lob, hava yolu, damar segmentasyonu |
| **nnU-Net v2** | TotalSegmentator'ın altyapısı |

### Görüntü G/Ç ve işleme

| Kütüphane | Kullanım |
|---|---|
| **nibabel** | NIfTI okuma/yazma, voxel aralığı |
| **SimpleITK** | Geniş format desteği (DICOM, NRRD, MHA) |
| **pydicom** | DICOM başlık okuma, mahremiyet denetimi |
| **dicom2nifti** | DICOM serisi → NIfTI |
| **scikit-image** | `marching_cubes` |
| **SciPy** | `ndimage.label`, `binary_fill_holes`, `zoom`, `ConvexHull` |
| **NumPy** | Dizi işlemleri |

### 3B ve mesh

| Kütüphane | Kullanım |
|---|---|
| **PyVista / VTK** | `PolyData`, Taubin + Laplacian yumuşatma, STL yazma |
| **trimesh** | glTF/GLB dışa aktarım, PBR materyal, hacim ve convex hull |
| **Three.js r160** | WebGL 2.0 render (vendor'lanmış) |

### Arayüz ve raporlama

| Kütüphane | Kullanım |
|---|---|
| **PyQt5** | Masaüstü arayüzü, dock panelleri, `QSettings` |
| **PyQtWebEngine** | Gömülü Chromium (3B görünüm) |
| **matplotlib** | 2B kesit görüntüleme |
| **Pillow** | A3 poster üretimi, logo/simge işleme |

### Araçlar

| Kütüphane | Kullanım |
|---|---|
| **PyYAML** | `config.yaml` |
| **scikit-learn** | `train_test_split` |
| **tqdm** | Eğitim ilerleme çubuğu |
| **TensorBoard** | Deney takibi |
| **PyInstaller** | Yalnızca küçük başlatıcı |

---

## 17. Dosya referansı

```
src/
├── data/
│   ├── dataset.py              62   MSD veri eşleştirme, CacheDataset, %80/20 ayrım
│   └── preprocessing.py       121   4 transform zinciri (eğitim/doğrulama/çıkarım×2)
├── models/
│   └── unet3d.py               51   MONAI UNet yapılandırması
├── training/
│   └── train.py               105   Eğitim döngüsü, DiceCELoss, en iyi checkpoint
├── inference/
│   └── predict_and_visualize.py 245 4 çıkarım fonksiyonu + son işleme, karar eşiği
├── visualization/
│   ├── combine_full_scene.py  138   Tümör + TotalSegmentator + segment birleştirme
│   ├── mesh_export.py         105   Marching cubes, Taubin, glTF dışa aktarım
│   ├── lung_context.py         70   Kaba akciğer maskesi (görsel bağlam)
│   ├── vessel_integration.py   92   Damar mesh'leri, kalp çıkarma
│   └── scene_render.py         55   PyVista sahne (CLI)
├── analysis/
│   ├── measurements.py        152   Hacim, çap, lob, odak sayısı
│   ├── lobe_qc.py             205   Lob hacim makullük denetimi (z-skoru)
│   ├── segments.py            298   Bronkopulmoner segmentler (18 adet)
│   └── report.py              155   Qt PDF motoruyla rapor + lob denetimi
├── io_tools/
│   └── dicom_import.py        130   DICOM/NRRD/MHA → NIfTI
├── utils/
│   └── dicom_io.py             58   Mahremiyet denetimi
└── gui/
    ├── app.py                2452   Ana uygulama, dock mimarisi, HTTP sunucusu
    └── threejs_viewer/
        ├── index.html         460   Three.js sahnesi + JS API
        └── vendor/                  three.js r160 (1,3 MB)

scripts/
├── eval_dice.py                   Doğrulama Dice ölçümü
├── esik_taramasi.py               Karar eşiği taraması + leave-one-out
├── lobe_qc_dogrula.py             Lob denetimi kalibrasyonu (20 hasta)
├── segment_dogrula.py             Segment çıkarımı doğrulaması
└── lobe_qc_kalibrasyon.json       Kalibrasyon ham ölçümleri

packaging/
├── build_package.py               Windows dağıtım paketi
├── make_release_zip.py            Release ZIP üreticisi
├── md_to_pdf.py                   Markdown → PDF dönüştürücü
├── launcher.py                    Küçük başlatıcı (PyInstaller)
├── install_unix.sh                macOS/Linux kurulum (TEST EDİLMEDİ)
├── build_poster.py                A3 kullanma kılavuzu
├── SISTEM_GEREKSINIMLERI.md
└── MAC_LINUX_KURULUM.md

configs/config.yaml                Tüm parametreler
outputs/checkpoints/best_model.pth Eğitilmiş model (18,4 MB)
```

---

## 18. Lob segmentasyonu makullük denetimi

### 18.1 Sorun

Gerçek bir hastada, sol üst lobu rezeksiyonla çıkarılmış olmasına rağmen
sahnede o lob sapasağlam göründü. Sebep bir kodlama hatası değil, kullanılan
modelin yapısal sınırı:

TotalSegmentator'ın altındaki nnU-Net, her vokseli beş lob sınıfından birine
atayan bir sınıflandırıcıdır; **"burada lob yok" diyebileceği bir çıktı sınıfı
yoktur.** Eğitim kümesi de neredeyse tamamen sağlam anatomiden oluşur.
Lobektomi sonrası kalan akciğer genişleyip boşluğu doldurur; ağ bu genişlemiş
**gerçek** dokunun bir kısmını, çıkarılmış lobun etiketiyle işaretler.

Bizim boru hattımız durumu ağırlaştırıyor: marching cubes + Taubin yumuşatma,
hatalı etiketi pürüzsüz ve kapalı bir yüzeye çevirir. Modelin tahmin
yürüttüğüne dair hiçbir görsel ipucu kalmaz; kullanıcıda yersiz güven oluşur.

### 18.2 Denenip elenen yöntemler

Üçü de gerçek hastada ölçülerek elendi.

**Yoğunluk (HU) testi — çalışmadı.**
Beklenti: uydurma lob, ameliyat boşluğunun üstüne oturur ve ortalama HU'su
0'a yaklaşır. Ölçüm:

| Lob | Hacim | ort. HU | havalı voksel |
|---|---|---|---|
| Sol üst | 392 cm³ | −763 | %95,7 |
| Sol alt | 716 cm³ | −695 | %93,6 |
| Sağ üst | 860 cm³ | −740 | %94,9 |
| Sağ orta | 321 cm³ | −774 | %95,1 |
| Sağ alt | 786 cm³ | −685 | %92,3 |

Beş lobun da yoğunluğu normal parankim değerinde. Sebep: ağ boşluğu boyamıyor,
**komşu lobun gerçek dokusunu çalıyor.** Maske sahici parankim üstünde
oturduğundan yoğunluk testi hiçbir şey yakalayamıyor.

**Fissür testi — pozitif kontrolde başarısız.**
Beklenti: gerçek lob sınırında fissür çizgisi HU yükselişi yaratır. Ölçüm: sağ
akciğerin **gerçek** major fissüründe yükseliş **+0 HU**. 1,25 mm kesit
kalınlığı ve STANDARD çekirdekte fissür, kısmi hacim etkisiyle ortalamanın
içinde kayboluyor. Kontrolü geçemeyen test geçersizdir, kullanılmadı.

**Cerrahi zımba arama — bu hastada sonuç vermedi.**
Akciğer içinde metalik yoğunluk (HU > 1800) bulunamadı; yüksek HU kümelerinin
tamamı omuz/boyun seviyesinde damar kontrastı ve ışın sertleşmesi artefaktıydı.
Zımba bulunması güçlü kanıttır, bulunmaması rezeksiyonu dışlamaz.

### 18.3 Uygulanan yöntem

Her lobun hacmi toplam akciğer hacmine oranlanır. Oran kullanmak, kişiden
kişiye değişen mutlak akciğer hacmini sadeleştirir. Rezeksiyon iki yönlü iz
bırakır: çıkarılan lobun etiketi beklenenden küçük kalır, komşu/karşı loblar
telafi edici genişlemeyle büyür.

**Eşik tahminle değil ölçümle belirlendi.** İlk sürümde literatürden alınan
beklenen orandan %40 sapma şüpheli sayılıyordu. Task06_Lung'dan 20 rezeksiyonsuz
hastada denendi ve **3 yanlış alarm** verdi (%15). Sebebi, lob oranlarının
sağlam akciğerde bile geniş dağılması: ölçülen standart sapma lob başına
%2,0–4,4 ve sağ orta lob gibi küçük loblarda bağıl sapma tek vakada +%64'e
çıkabiliyor.

Sabit yüzde eşiği bırakıldı; her lob kendi **ölçülen** dağılımına göre
z-skoruyla değerlendiriliyor:

| Lob | ölçülen oran | std |
|---|---|---|
| Sağ üst | %22,8 | 3,0 |
| Sağ orta | %9,8 | 2,0 |
| Sağ alt | %21,5 | 4,4 |
| Sol üst | %25,3 | 4,0 |
| Sol alt | %20,6 | 4,4 |
| **Sol akciğer payı** | **%45,9** | **2,1** |

Literatür değeri yerine kendi ölçümümüz kullanılıyor, çünkü bu dağılım
TotalSegmentator'ın kendi çıktısına aittir; aracın sistematik eğilimi böylece
hesaba katılmış olur.

### 18.4 Ölçülen başarım

z = 3 eşiğinde:

| | Sonuç |
|---|---|
| 14 kontrol hastası (rezeksiyonsuz) | **0 işaretleme** |
| Test hastası, sol üst lob | işaretlendi, z = −3,1 |
| Test hastası, sol taraf oranı | işaretlendi, z = −4,7 |

Taraf oranı en güçlü ayırt edici çıktı: kontrol hastalarında sol akciğer
toplamın %43–50'si, test hastasında %36.

Sonuç arayüzde uyarı penceresi olarak gösterilir ve PDF rapora "Lob Hacim
Denetimi" bölümü olarak girer.

### 18.5 Sınırlar

Kalibrasyon 14 hastaya dayanıyor; standart sapma tahminleri bu sayıda oynaktır.
Kontrol grubu tek veri setinden geliyor ve hepsi tümörlü hasta. Tümör veya
atelektazi de lob hacmini değiştirebileceğinden işaretlenen her lob rezeksiyon
anlamına gelmez; uyarı metni üç olasılığı birlikte anar. **Tanı değildir**,
"bu lobun segmentasyonuna güvenme" uyarısıdır.

Kod: `src/analysis/lobe_qc.py` · kalibrasyon: `scripts/lobe_qc_dogrula.py`

---

## 19. Bronkopulmoner segmentler

### 19.1 Gereksinim

Göğüs cerrahisi danışmanımız, akciğerin lob düzeyinin altında
**bronkopulmoner segmentlere** ayrılmasını istedi ve segmentlerin hastanın
kendi bronş dallanmasından türetilmesi gerektiğini belirtti. Sınırların
yaklaşık çizilmesinin kabul edilebilir olduğunu da açıkça söyledi — klinik
pratikte de yaklaşık çizilir.

Hedef yapı: **sağda 10, solda 8** segment. Lingula sol üst lobun parçası sayılır
(S4–S5); sağ orta lobun soldaki karşılığıdır. Solda S7 yoktur.

| Lob | Segmentler |
|---|---|
| Sağ üst | S1, S2, S3 |
| Sağ orta | S4, S5 |
| Sağ alt | S6, S7, S8, S9, S10 |
| Sol üst | S1+2, S3, S4, S5 |
| Sol alt | S6, S8, S9, S10 |

**Neden S numarası, neden apikal/posterior değil.** Bir dalın anatomik kimliğini
konumundan tahmin etmek hataya açıktır. Numaralandırma yanlış isimlendirme
riskini ortadan kaldırır; danışmanımız da bu yaklaşımı onayladı.

### 19.2 Hazır çözüm neden yok

- TotalSegmentator'ın 53 görevi arasında akciğer segmenti **yok**; karaciğer
  için segment modeli var, akciğer için yok.
- Çağrılabilecek, önceden eğitilmiş bir akciğer segmenti modeli bulunmuyor.
- Segment etiketli public BT veri seti bulunamadı; hava yolu setleri
  (AeroPath vb.) yalnızca trakea ve bronş etiketi içeriyor.
- Literatürdeki en güncel çalışma (Chen ve ark., *Quantitative Imaging in
  Medicine and Surgery*) beş aşamalı bir zincir kuruyor: akciğer → lob → bronş
  ağacı → dal etiketleme → segment. Kritik aşama olan segmental bronş
  adlandırması insan müdahalesi gerektirdiği için çalışma yarı otomatik.

Dolayısıyla yöntemi kendimiz kurduk.

### 19.3 Uygulanabilirlik ölçümü

Segmental bronşlar 3.–4. kuşakta bulunur. Hava yolu maskesi oraya kadar
inemiyorsa bölünme mümkün olmaz. Test hastasında ölçüldü:

| Lob | Gereken segment | Bulunan ayrı dal | Maks kuşak |
|---|---|---|---|
| Sağ üst | 3 | 58 | 17 |
| Sağ orta | 2 | 21 | 23 |
| Sağ alt | 5 | 37 | 16 |
| Sol üst | 4 | 12 | 11 |
| Sol alt | 4 | 37 | 16 |

Ağaç fazlasıyla yeterli; bölünme konumsal tahminle değil gerçek dallanmayla
yapılabiliyor.

### 19.4 Denenip elenen yöntemler

**1. "En kalın dalı böl" ile doğrudan n alt ağaca bölme.** Her adımda bir dev
bir cüce alt ağaç çıkıyor. Dev alt ağacın iskeleti lobun tamamını kat ettiği
için en-yakın-dal ataması hacmin %90'ını ona veriyordu: sağ alt lobda S6
**689 cm³**, S7 ve S8 **boş**.

**2. Kuşak sırasına (FIFO) göre bölme.** Üst lobları düzeltti, alt loblarda
aynı kaldı; yürüyüş alt loblarda yalnızca 1–3 dal üretebiliyordu.

**3. Yürüyüşü lob maskesiyle sınırlama.** Daha kötü sonuç verdi. Hiler
segmental bronşlar parankim maskesinin dışında, mediastinal olukta seyrettiği
için bağlantı kopuyor ve sağ alt lob tamamen boş çıkıyordu.

### 19.5 Uygulanan yöntem

Ağaç yürüyüşü tamamen bırakıldı; doğrudan ayrıştırma kullanılıyor:

1. Hava yolu maskesi iskeletleştirilir (tek voksel kalınlığında ağaç).
2. Her lobun içindeki iskeletten **dallanma noktaları** (26-komşulukta üç ve
   daha fazla komşusu olan vokseller) çıkarılır; geriye kalan bağlantılı
   parçaların her biri tek bir bronş dalıdır.
3. Bu dallar, ağırlık merkezlerinin RAS koordinatı üzerinden k-ortalamalarla
   lobun segment sayısı kadar gruba toplanır; her dal kendi voksel sayısıyla
   ağırlıklandırılır.
4. Lob parankimindeki her voksel **en yakın dal grubuna** atanır (voksel
   anizotropisi hesaba katılarak mesafe dönüşümüyle).

Grupların S numaralarına eşlenmesi konumsal imzayla yapılır (en yukarıdaki,
en öndeki, en dış yandaki…) ve greedy'dir: her numaraya en uygun grup atanır,
atanan grup bir daha kullanılmaz.

### 19.6 Ölçülen sonuç

Sol üst lob rezeksiyonlu test hastasında:

- **18/18 segment** üretildi, uyarı yok
- Toplam hacim 3075 cm³ — lob toplamıyla **birebir aynı**
- Lob içi dağılım dengeli, hiçbir segment lobu yutmuyor
  (sağ alt lob %26/12/18/23/22; S7'nin en küçük olması anatomik olarak doğru)
- Her segmentin vokselllerinin **%100'ü tek bağlı parçada**
- Kesit görüntüsünde hilustan dışa açılan kama şekilli bitişik bölgeler

**Altı ek hastada doğrulandı** (Task06_Lung, rezeksiyonsuz):

| Hasta | Segment | Lob başına bulunan dal | Hacim payı | Bütünlük | Süre |
|---|---|---|---|---|---|
| lung_001 | 18/18 | 75, 40, 120, 74, 89 | %15–66 | ≥%99,7 | 955 sn |
| lung_003 | 18/18 | 45, 22, 76, 57, 66 | %13–68 | %100 | 910 sn |
| lung_004 | 18/18 | 55, 25, 74, 58, 77 | %11–60 | %100 | 462 sn |
| lung_005 | 18/18 | 48, 24, 47, 60, 18 | %6–70 | ≥%99,1 | 377 sn |
| lung_006 | 18/18 | 50, 33, 61, 79, 86 | %13–56 | ≥%99,8 | 614 sn |
| lung_009 | 18/18 | 45, 10, 45, 45, 49 | %10–71 | ≥%94,0 | 363 sn |

Test hastasıyla birlikte **yedi hastanın hepsinde 18/18 segment** üretildi, hiç
uyarı çıkmadı. En düşük bölge bütünlüğü %94, en küçük segment payı %6,3.

Dal sayıları gereken 3/2/5/4/4'ün her hastada kat kat üstünde; yöntem dal
bulma darboğazına hiç girmedi.

**Süre hacimle ölçekleniyor.** Ortalama 614 sn, ama lung_006 (148,6 M voksel,
567 kesit) diğerlerinin iki katı büyüklükte ve belirgin şekilde uzun sürdü.
Baskın maliyet lob başına yapılan mesafe dönüşümüdür.

### 19.7 Sahneye bağlanma

Segmentler lobları tam olarak böldüğü için **ayrı bir etiket haritasından**
üretilirler; lobların etiket hacmine yazsalardı lobları silerlerdi. Mesh
üretimi aynı `export_all_structures` çağrısıyla, ikinci bir hacim üzerinden
yapılır.

Renkler lobun ana tonundan türetilir; aynı lobun segmentleri parlaklık
kaydırmasıyla ayrışır. Varsayılan saydamlık 0,18 — segmentler loblarla aynı
hacmi kapladığından açıkken sahneyi kapatmasın diye düşük tutuldu; kullanıcı
Yapılar panelinden tek tek açabilir.

### 19.8 Sınırlar

Sınırlar **yaklaşıktır**. Gerçek segment sınırları intersegmental venlerle
belirlenir ve BT'de kesin seçilemez. S numaralarının anatomik karşılığı
konumdan tahmin edilmiştir. **Tanı aracı değildir.**

Çıkarım hasta başına yaklaşık 4 dakika sürer; baskın maliyet lob başına yapılan
mesafe dönüşümüdür. `configs/config.yaml` içindeki
`visualization.bronkopulmoner_segmentler` bayrağıyla kapatılabilir.

Kod: `src/analysis/segments.py` · doğrulama: `scripts/segment_dogrula.py`

---

## 20. Tümör karar eşiği

### 20.1 Sorun

Model sistematik olarak **eksik** segmente ediyor: doğrulama setinde tahmin
edilen tümör voksel sayısının gerçeğe oranı **0,305**. İki sınıflı softmax'ta
`argmax` almak p > 0,50 demektir ve bu eğilimi düzeltmez.

### 20.2 Eşik taraması

13 hastalık doğrulama setinde, eğitimle aynı bölmeyle (`test_size=0.2`,
`random_state=42`) tüm eşikler tarandı:

| Eşik | Ortalama Dice |
|---|---|
| 0,50 (argmax, eski) | 0,2828 |
| 0,25 | 0,2972 |
| 0,10 | 0,3178 |
| **0,05** | **0,3278** ← tepe |
| 0,02 | 0,2412 |
| 0,01 | 0,0925 |

En iyi eşiği aynı sette seçip aynı sette raporlamak iyimser olduğundan
**leave-one-out** tahmini de hesaplandı: her hasta için eşik diğer 12 hastadan
seçilip o hastada ölçüldü. Dürüst rakam **0,3135**, net kazanç **+0,0307
(%+11)**.

### 20.3 Kazancın neden sınırlı olduğu

Sorunun tamamı eşik değil. En iyi eşikte bile hasta bazında Dice **0,009 ile
0,749** arasında değişiyor ve üç hastada model fiilen hiçbir şey bulamıyor
(0,009 / 0,058 / 0,147). Eşik düşürmek bulunamayan tümörü bulduramaz; yalnızca
bulunan ama cimri davranılan bölgeleri genişletir. Buna karşılık bir hastada
Dice 0,029'dan 0,524'e çıkıyor.

Hasta başına en iyi eşik 0,05 ile 0,75 arasında değişiyor; tek küresel eşik bir
uzlaşmadır.

Asıl darboğaz **veri azlığıdır**: 63 hastanın 50'siyle eğitilmiş bir 3B U-Net
aç kalır. Kalıcı çözüm, etiket tanımı bizimkiyle örtüşen bir veri setinin
(örneğin NSCLC-Radiomics/Lung1, 420 hasta, GTV konturlu) eklenip yeniden
eğitimdir. LIDC-IDRI'nin 1000 hastası bu iş için uygun değildir: o bir *nodül*
setidir, dört radyolog bağımsız işaretlemiştir ve nodüllerin önemli kısmı iyi
huyludur — eklemek veriyi çoğaltmaz, etiketin tanımını değiştirir.

### 20.4 Uygulama

Değer `configs/config.yaml` → `inference.tumor_threshold` ile değiştirilebilir;
varsayılan 0,05. Yeniden eğitim gerektirmez, yalnızca çıkarım tarafını etkiler.
0,10 değeri yalnızca 0,01 Dice kaybettirip daha az agresiftir.

**Uçtan uca doğrulandı.** Tam çözünürlüklü çıkarım hattında bir doğrulama
hastasında ölçüm:

| Eşik | Tahmin edilen tümör vokseli |
|---|---|
| 0,50 (eski `argmax`) | 692 |
| 0,05 (yeni varsayılan) | 12.418 |
| **Gerçek maske** | **27.311** |

Eski davranış gerçek hacmin %2,5'ini, yeni eşik %45'ini üretiyor. Eksik
segmentasyon tamamen çözülmedi ama büyüklük mertebesi değişti.

Kod: `src/inference/predict_and_visualize.py` · tarama:
`scripts/esik_taramasi.py`

---

## 21. Histerezis eşikleme

### 21.1 Karar eşiğinin bedeli

Karar eşiğini 0,50'den 0,05'e indirmek (§20) eksik segmentasyonu belirgin
biçimde düzeltti ama bir bedeli vardı: yanlış pozitif odaklar. Lob filtresi
uygulandıktan sonra bile hasta başına **5,0 yanlış odak** kalıyordu.

### 21.2 Ayırt edici özelliğin ölçülmesi

Filtre uydurmadan önce, her tahmin bileşeni tek tek ölçülüp gerçek mi sahte mi
olduğu etiketlendi (`scripts/yanlis_pozitif_analizi.py`). Beş özellik
karşılaştırıldı:

| Özellik | Gerçek tümör (medyan) | Sahte leke (medyan) | Ayrım |
|---|---|---|---|
| **Maksimum olasılık** | **0,970** | **0,214** | çok güçlü |
| 90. yüzdelik olasılık | 0,905 | 0,136 | çok güçlü |
| Boyut (voksel) | 1990 | 161 | güçlü |
| Ortalama olasılık | 0,399 | 0,087 | güçlü |
| Merkezilik | 0,538 | 0,475 | **yok** |

**Merkezilik sonucu önemlidir:** yanlış pozitiflerin hiler bölgede toplandığı
hipotezi ölçümle **elendi**. Anatomik bir dışlama kuralı yazılsaydı boşa
çalışılmış olurdu.

Asıl ayırt edici, lekenin **en emin noktası**. Gerçek tümörlerin içinde modelin
%97 emin olduğu bir çekirdek var; sahte lekelerde en emin nokta bile %21'de
kalıyor — düşük güvenli yayvan bulaşmalar.

### 21.3 Yöntem

Görüntü işlemede kenar bulmanın klasik yöntemi olan **histerezis eşikleme**
uygulandı: iki eşik kullanılır.

- **Düşük eşik (0,05)** lekenin *sınırını* belirler, böylece hacim doğru kalır
- **Çekirdek eşiği (0,20)** lekenin *kabulünü* belirler, çekirdeksiz leke atılır

```python
maske = (olasilik > esik)
etiket, n = ndimage.label(maske)
en_yuksek = ndimage.maximum(olasilik, etiket, index=range(1, n + 1))
# Cekirdegi olmayan bilesen atilir
maske = np.isin(etiket, [i + 1 for i, v in enumerate(en_yuksek) if v >= cekirdek])
```

### 21.4 Çekirdek eşiğinin seçimi

13 hastalık doğrulama setinde tarandı:

| Ayar | Tespit (>=1 vok) | Tespit (>=%10) | YP/hasta | Hacim medyanı |
|---|---|---|---|---|
| 0,05 çekirdeksiz | %81,2 | %75,0 | 5,0 | 0,691 |
| 0,05 + çekirdek 0,15 | %81,2 | %75,0 | 2,9 | 0,689 |
| **0,05 + çekirdek 0,20** | **%81,2** | **%75,0** | **2,5** | **0,689** |
| 0,05 + çekirdek 0,25 | %75,0 | %68,8 | 2,4 | 0,688 |
| 0,05 + çekirdek 0,80 | %68,8 | %68,8 | 0,8 | 0,675 |
| 0,10 düz | %81,2 | %68,8 | 2,9 | 0,604 |

**0,20 takas gerektirmiyor:** tespit oranı ve hacim aynı kalırken yanlış
pozitifler yarıya iniyor. 0,25'te bir lezyon kayboluyor, sınır tam orada.

Histerezis, düz eşik yükseltmeye de üstün: `0,05 + çekirdek 0,50` ile
`0,10 düz` aynı tespit oranını verir (%68,8) ama histerezis daha az yanlış
pozitif (1,9 / 2,9) **ve** daha iyi hacim (0,688 / 0,604) üretir. Düz eşik
yükseltmek sınır ile kabulü birlikte kısıtladığı için hacmi de kurban eder.

Değer `configs/config.yaml` içindeki `inference.tumor_core_threshold` ile
değiştirilebilir; 0 yazmak histerezisi kapatır.

Kod: `src/inference/predict_and_visualize.py`, `_maskeye_cevir`

---

## 22. Eksik lobun modellenmesi

### 22.1 Uyarmak yetmiyordu

§18'deki lob hacim denetimi rezeksiyonlu hastayı yakalıyordu ama yalnızca
**uyarı** veriyordu; model olmayan lobu çizmeye devam ediyordu. Kullanıcı
talebi açıktı: hatayı söylemek değil, eksik olan parçayı eksik göstermek
gerekiyordu.

### 22.2 Önce şu soru yanıtlandı: ağ görüntüyü mü takip ediyor?

Modeli düzeltmeden önce, modelin neden yanıldığını kesin bilmek gerekiyordu.
Sağlam bir hastanın BT'sinde sağ orta lobun bölgesi yumuşak doku değerine
(+40 HU) boyandı ve TotalSegmentator yeniden çalıştırıldı
(`scripts/goruntuye_uyuyor_mu.py`):

| Lob | Önce | Sonra | Değişim |
|---|---|---|---|
| Sol üst | 1414 cm³ | 1414 cm³ | +0% |
| Sol alt | 1223 cm³ | 1223 cm³ | +0% |
| Sağ üst | 1188 cm³ | 1162 cm³ | -2% |
| **Sağ orta (silinen)** | **660 cm³** | **22 cm³** | **-%97** |
| Sağ alt | 1190 cm³ | 1171 cm³ | -2% |

**Sonuç: ağ görüntüyü takip ediyor.** Şablon veya ortalama anatomi çizmiyor;
kanıt silindiğinde üretim %97 düşüyor.

O hâlde rezeksiyonlu hastadaki başarısızlık nedir? Gerçek lobektomide boşluk
**boş kalmaz** -- komşu akciğer genişleyip orayı doldurur. Ağ oraya bakar,
gerçekten akciğer görür (doğru), ama beş lob sınıfından birine atamak zorunda
olduğu için konum önyargısıyla yanlış lobu seçer. Yani **uydurulmuş doku
değil, yanlış etiketlenmiş gerçek doku**.

### 22.3 Çözüm: silmek değil, devretmek

Bu ayrım çözümü belirler. Vokseller **silinmez**, komşu loba **devredilir**:

```
Sol üst lob  z = -3,1  ->  saptanmadı
   maskesi boşaltılır, vokselleri sol alt loba eklenir
   3B sahnede sol üst lob YOK
   o lobun segmentleri (S1+2, S3, S4, S5) üretilmez
```

Silmek, var olan gerçek dokuyu ekrandan kaldırmak olurdu -- olmayan lobu
çizmek kadar yanıltıcı. Ölçüm o dokunun gerçek olduğunu söylüyor: rezeksiyonlu
hastada beş lobun da ortalama yoğunluğu normal parankim değerinde
(-685...-774 HU).

Düzeltme mesh ve segment üretiminden **önce** yapılır; ikisi de aynı `.nii.gz`
dosyalarını okuduğu için düzeltme hem 3B sahneye hem segmentlere taşınır.

### 22.4 Gerçek hastada doğrulama

Lobektomi geçirmiş hastada ölçüldü:

| Lob | Önce | Sonra |
|---|---|---|
| Sol üst lob | 392 cm³ | **0** |
| Sol alt lob | 716 cm³ | **1108** (716 + 392) |
| Sağ üst / orta / alt | 860 / 321 / 786 | değişmedi |
| **TOPLAM** | **3075 cm³** | **3075 cm³** |

Toplam hacim birebir aynı: hiçbir doku yaratılmadı veya yok edilmedi, yalnızca
yanlış etiket düzeltildi.

Yalnızca **beklenenden küçük** (z < -3) loblar işlenir; büyük çıkan bir lob
rezeksiyon değil telafi edici genişlemedir ve silinmesi yanlış olur.

`configs/config.yaml` içindeki `visualization.eksik_lob_duzelt` ile
kapatılabilir.

Kod: `src/analysis/lobe_qc.py`, `eksik_loblari_devret`

---

## 23. Damar maskelerinin görüntüye oturtulması

### 23.1 İki ölçüm yanlış soruyu sordu

Göğüs cerrahisi danışmanımız damarların anatomik olarak bu kadar kalın
olmadığını söyledi. İlk iki ölçüm onu doğrulamadı, çünkü ikisi de yanlış
soruyu soruyordu:

1. *Maske içindeki mesafe dönüşümünün medyanı 1,46 mm, makul.* Mesafe
   dönüşümü maskenin içindeki **her** voksel için hesaplanır; kalın damarlar
   çok daha fazla voksel içerdiği için dağılımı kendilerine çeker.
2. *Merkez hattı çapı 3,0 mm, subsegmental aralıkta, makul.* Bu ölçüm
   maskenin **kendisini doğru varsayıyor**; görüntüyle uyuşup uyuşmadığını
   sormuyor.

### 23.2 Doğru soru: sınır görüntüde nereye oturuyor?

Kontrastlı BT'de damar lümeni parlak (HU yaklaşık +100), parankim koyu
(yaklaşık -780). Maske sınırından içeri doğru HU profili çıkarıldı
(`scripts/damar_siniri_dogru_mu.py`, gerçek hasta):

| Sınıra göre | Medyan HU | Damar yoğunluğunda |
|---|---|---|
| +3 mm ve içi | 91 | %99,8 |
| +2...3 mm | 72 | %95,9 |
| +1...2 mm | -148 | %42,9 |
| **0...+1 mm (sınır içi)** | **-526** | **%6,8** |
| -1...0 mm (dışı) | -730 | %0,9 |

Maskenin en dıştaki 1-2 mm'lik kabuğu damar değil, parankim. Akciğer içinde
maske hacminin yalnızca **%26'sı** damar yoğunluğunda. Cerrahın gözlemi doğru.

### 23.3 Yöntem: ölçülen eşikle daraltma

Maske içinde kalıp HU eşiğinin altında olan vokseller atılır. Bu veriyi bozmak
değil -- segmentasyonun **kullanmadığı** görüntü kanıtını uygulamak.

Eşik sabit yazılmaz, **her hastada ölçülür**: kısmi hacim etkisinde bir voksel,
değeri lümen ile parankimin tam ortasındaysa yarı yarıya damardır; gerçek
yüzey oradadır.

```
esik = (lumen_hu + parankim_hu) / 2
lumen_hu    = maskenin 2 mm ve derinindeki medyan HU
parankim_hu = damar disi akcigerin medyan HU degeri
```

Kontrastsız çekimde lümen yaklaşık +40 HU olur ve eşik kendiliğinden kayar.

Ölçülen sonuç (gerçek hasta):

| Yapı | Önce | Sonra | Eşik | Lümen / parankim |
|---|---|---|---|---|
| Arter | 195 cm³ | 138 cm³ (-%29) | -336 HU | +105 / -776 |
| Ven | 214 cm³ | 156 cm³ (-%27) | -315 HU | +145 / -775 |

Akciğer içine sınırlandığında kazanç daha büyük (103 -> 43 cm³, -%58): en çok
kırpılan yer tam da sorunlu yer, çeperdeki sahte ince dallar. Hiler ana
damarlar neredeyse dokunulmadan kalır.

**Hava yoluna uygulanmaz:** orada lümen havadır, mantık ters çalışır.

### 23.4 Damar segmentasyonunun anatomik tutarlılığı

Doğruluk ölçülemiyor (damar etiketli referans veri yok), ama anatominin
kendisinden gelen tutarlılık koşulları ölçülebilir
(`scripts/damar_tutarlilik.py`):

| Test | Sonuç |
|---|---|
| Bağlantılılık, arter | 68 parça, hacmin **%97,6'sı** tek bağlı ağaçta |
| Bağlantılılık, ven | 55 parça, **%98,7** |
| Arter-ven doğrudan örtüşme | **0 voksel** |
| Arter-ven teması | ven hacminin %1,1'i |
| Periferik erişim | akciğer vokselinin damara medyan mesafesi **4,0 mm** |
| Kontrast | aorta medyan **174 HU**, kontrastlı çalışma |

### 23.5 Arter/ven ayrımının bağımsız doğrulanması

Anatomide sert bir kural var: pulmoner **arterler bronşa eşlik eder**
(bronkoarteriyel çift), **venler intersegmentaldir**. TotalSegmentator'ın damar
görevi bizim hava yolu maskemizi girdi olarak kullanmadığı için bu, bağımsız
bir doğrulama sağlar (`scripts/arter_ven_dogrula.py`):

| Kalibre | Arter, hava yoluna | Ven, hava yoluna | Fark |
|---|---|---|---|
| Tümü | 6,1 mm | 10,9 mm | **+4,8 mm** |
| İnce (< 2 mm) | 6,5 mm | 11,4 mm | +4,9 mm |
| Orta (2-4 mm) | 4,0 mm | 6,5 mm | +2,5 mm |

Mann-Whitney U: **p < 0,001**, etki büyüklüğü +0,308. Ağın arter dediği yapı
hava yoluna sistematik olarak daha yakın; bronkoarteriyel eşleşme kuralı
sağlanıyor.

**Sınır:** etki büyüklüğü orta düzeyde, yani ayrım *ortalamada* doğru;
tek tek damar düzeyinde yanlış etiketler olabilir. Bu yüzden ölçüm
raporlanır, düzeltme amacıyla **kullanılmaz** -- doğru etiketleri de bozardı.

Kod: `src/analysis/damar_rafine.py`

---

## 24. Arayüz yeniden düzenlemesi

### 24.1 Sahnede lob yok, segment var

Bronkopulmoner segmentler lobları **tam olarak** böldüğü için ikisi birlikte
gösterildiğinde akciğerin hacmi iki kez kaplanıyordu: ışık fazladan 18 yarı
saydam kabuktan geçiyor, sahne sütlü bir pusa dönüşüyor ve damar ağaçları
kayboluyordu. Aynı GLB segmentler hariç tutularak renderlendiğinde sahne
tertemiz çıkıyor; fark tamamen bu katmandan geliyordu.

Loblar sahneden çıkarıldı. Lob bilgisi kaybolmuyor: her segment kendi lobunun
renk ailesinden boyanıyor ve panelde lobuna göre gruplanıyor. Lob maskeleri
lob hacim denetiminde ve tümör konum ölçümünde kullanılmaya devam ediyor.
Segment üretimi başarısız olursa sahne loblara geri düşer.

### 24.2 Yapılar paneli: tablo yerine kategorik ağaç

Yapı sayısı 9'dan 27'ye çıkınca (5 lob + 3 yol + tümör + 18 segment) düz tablo
kullanılamaz hâle gelmişti. `QTableWidget` yerine `QTreeWidget`:

```
> Sağ akciğer - segmentler (10)   [göz] [---saydamlık---]
> Sol akciğer - segmentler (8)    [göz] [---saydamlık---]
v Hava yolu (1)                   %95
v Damarlar (2)                    %35   (ven kapalı)
v Tümör (1)                       %100
```

Grup satırındaki tek onay kutusu ve tek sürgü altındaki her şeye uygular.
Hava yolu damarlardan **ayrı** gruptadır: varsayılan saydamlıkları çok farklı
(%95 / %35) ve tek grup sürgüsü üçünü birden aynı değere çekiyordu.

Dört görünüm önayarı: **Genel bakış / Sadece segmentler / Damarsız /
Tümör odaklı**.

### 24.3 Dört tuş bire indi

| Kaldırılan | Sebep |
|---|---|
| DICOM-NIfTI Dönüştür | Dönüşüm artık Detaylı Sahne Oluştur içinde sessizce yapılıyor; DICOM serisi için klasördeki herhangi bir `.dcm` seçmek yeterli |
| 2B Kesit Analizi | Kesitler sahne bitince kendiliğinden yükleniyor |
| GLB Oluştur ve Görüntüle | Sahne oluşunca zaten otomatik export edilip görüntüleyiciye gönderiliyordu |

### 24.4 Aydınlatma

Ana ışık dünya uzayında **sabitti** (`keyLight.position.set(1, 1.6, 1.2)`);
kamera arkaya döndüğünde o yüz yalnızca %0,7 şiddetindeki dolgu ışığıyla
kalıyordu. Işıklar kameranın çocuğu yapıldı; hangi açıdan bakılırsa bakılsın
bakılan yüz aydınlık.

Ama ön/arka farkı tamamen kapanmadı. Asıl sebep **ortam haritasıydı**:
`scene.environment` (RoomEnvironment) dünya uzayında sabit bir yansıma
ortamıdır ve yüzeyin normaline göre ortamın farklı yerinden ışık yansıtır.
`envMapIntensity` 1,0 yerine 0,18 yapıldı; aydınlatmayı artık kamera ışıkları
belirliyor, dolayısıyla her açıdan aynı.

**Denenip geri alınan:** serbest (trackball) döndürme. `camera.up` her karede
kameranın kendi yukarı eksenine oturtulunca kutup kilidi kalkıyordu, teknik
olarak çalıştı; ama kullanıcı denetimin zorlaştığını bildirdi: sabit bir
yukarı ekseni olmayınca model yana yatıyor ve kullanıcı yönünü kaybediyor.
Kutup kilidi aslında bir yön duygusu sağlıyor.

### 24.5 Segment renkleri (iki kez yanlış yapıldı)

1. İlk sürüm parlaklığı -0,25...+0,25 kaydırıyordu; her lobun ilk segmentleri
   ana tondan **koyu** çıkıyor, siyah zeminde %28 saydamlıkla görünmüyordu.
2. İkinci sürüm bunu düzeltmek için **tüm kanalları** yukarı çekti. Parlaklık
   düzeldi ama renkler beyaza kayıp **doygunluğunu** kaybetti, soluk pastel.

Doğrusu RGB'de değil **HSV'de** çalışmak: ton ve doygunluk korunur, yalnızca
parlaklık değişir. Ölçülen sonuç: doygunluk 0,64-0,84, parlaklık 0,62-1,00.

---

## 25. Başarım ölçümü

### 25.1 Rapordaki beş hata

Gerçek bir hastanın raporu incelendiğinde beş ayrı sorun çıktı ve hepsi
düzeltildi:

| Sorun | Sebep | Çözüm |
|---|---|---|
| `Hacim 0,00 cm³` ama `çap 7,3 mm` | `trimesh.volume` yalnızca **kapalı** yüzeyde doğru; 7 mm'lik lezyonda marching cubes kapalı yüzey üretemiyor | Hacim **vokselden** hesaplanıyor |
| Bayat ölçüm riski | Mesh klasörü hastalar arasında temizlenmiyordu; tümörü olmayan hastada önceki hastanın `tumor.stl` dosyası okunabilirdi | Her çalıştırmada temizleniyor |
| `segment_sag_S1`, `airway` | Ad eşlemesi yalnızca `app.py` içindeydi | `src/analysis/yapi_adlari.py` |
| Model çıkarılmış lobu var gibi gösterir | §22 sonrası artık göstermiyor | Metin güncellendi |
| Tabloda Sol üst lob 377 cm³ | Üstte gösterilmiyor derken tabloda listeleniyordu | Saptanmadı, dokusu komşuya dahil edildi |

### 25.2 Ölçüm betiği

`scripts/basarim_olcumu.py` güncel yapılandırmayla tüm metrikleri tek koşuda
üretir. İki tür ortalama raporlanır çünkü **farklı şeyler söylerler**:

- **hasta-makro**: her hastanın metriği ayrı hesaplanıp ortalanır; küçük
  tümörlü hastalar büyüklerle eşit ağırlıkta olur. Literatürde standart.
- **havuz-mikro**: tüm hastaların TP/FP/FN değerleri toplanıp tek metrik
  hesaplanır; büyük tümörler ağır basar.

> **Not:** segmentasyonda **Dice ve F1 aynı metriktir** --
> `2TP / (2TP + FP + FN)`. Ayrı iki sayı olarak raporlamak yanıltıcı olur.

Özgüllük akciğer maskesi **içinde** hesaplanır; tüm hacim üzerinden
hesaplansaydı arka plan hacmi ezip her ayarda 0,999 verirdi.

### 25.3 Ölçülen başarım

13 hastalık doğrulama seti, 16 lezyon. Dört ayar aynı koşuda ölçüldü.

#### Güncel yapılandırma (eşik 0,05 + çekirdek 0,20)

| Metrik | hasta-makro | havuz-mikro |
|---|---|---|
| **Dice / F1** | **0,4195** (±0,208) | **0,4557** |
| IoU (Jaccard) | 0,2867 | — |
| Duyarlılık (recall) | 0,4759 | 0,3634 |
| Kesinlik (precision) | 0,5369 | 0,6108 |
| Özgüllük (akciğer içinde) | 0,9987 | — |
| Dice aralığı | 0,0149 – 0,6753 | — |
| Lezyon tespiti (≥1 voksel) | %81,2 | — |
| Lezyon tespiti (≥%10) | %75,0 | — |
| Yanlış pozitif / hasta | 2,5 | — |
| Hacim tahmin/gerçek (medyan) | 0,689 | — |

#### Ayarların karşılaştırması

| Ayar | Dice | Duyarlılık | Kesinlik | Tespit (≥%10) | YP/hasta |
|---|---|---|---|---|---|
| **0,05 + çekirdek 0,20** | **0,4195** | 0,4759 | 0,5369 | %75,0 | **2,5** |
| 0,05 çekirdeksiz | 0,4121 | 0,4759 | 0,4794 | %75,0 | 5,0 |
| 0,10 + çekirdek 0,20 | 0,3771 | 0,4007 | 0,5580 | %68,8 | 2,6 |
| 0,50 (`argmax`, eski) | 0,3046 | 0,2580 | 0,5593 | %56,2 | 1,5 |

**Histerezisin etkisi net:** çekirdek eşiği duyarlılığa **hiç dokunmadan**
(0,4759 → 0,4759) kesinliği 0,479'dan 0,537'ye çıkarıyor ve yanlış pozitifleri
yarıya indiriyor. Dice kazancı küçük (+0,007) ama kazanç Dice'ta değil,
kullanılabilirlikte.

**`argmax`'tan bugüne:** Dice 0,3046 → 0,4195 (**+%38 göreli**), lezyon
tespiti %56,2 → %75,0. Asıl kazanç duyarlılıkta: 0,258 → 0,476.

#### Önceki rakamla farkın sebebi

Daha önce raporlanan **0,3135**, lob maskesi filtresi **uygulanmadan**
ölçülmüştü. TotalSegmentator lob maskeleriyle akciğer dışı tahminler
elendiğinde kesinlik yükseliyor ve Dice buna bağlı olarak artıyor. Aynı
koşulda ölçülmüş `argmax` değeri de 0,2828 yerine 0,3046 çıkıyor — yani
karşılaştırma tutarlı, taban da birlikte yükseldi.

#### Seçim yanlılığı

**0,4195 iyimser bir rakamdır.** Hem karar eşiği (0,05) hem çekirdek eşiği
(0,20) bu doğrulama setinde seçildi ve aynı sette raporlanıyor. Yalnızca
karar eşiği için daha önce leave-one-out tahmini hesaplanmıştı ve ceza
−0,014 çıkmıştı (0,3278 → 0,3135). Benzer bir ceza varsayılırsa **dürüst
tahmin 0,40 civarındadır**. Kesin rakam için leave-one-out'un iki eşik
üzerinde birlikte koşturulması gerekir; henüz yapılmadı.

#### Özgüllüğün yorumu

0,9987 yüksek görünüyor ama **tek başına anlamsızdır**: akciğer içinde bile
tümör olmayan voksel sayısı tümörlüden binlerce kat fazla. Burada yalnızca
"model akciğeri baştan aşağı tümör diye boyamıyor" bilgisini verir. Klinik
olarak anlamlı olan kesinlik, duyarlılık ve hasta başına yanlış pozitif
sayısıdır.

Kod: `scripts/basarim_olcumu.py` · çıktı: `outputs/basarim_olcumu.json`

---

## Sorumluluk notu

Bu sistem otomatik segmentasyon ve derin öğrenme tabanlı tümör tahmini üretir.
Üretilen ölçümler ve görselleştirmeler **tanı aracı değildir**; hekim
değerlendirmesi gereklidir.
