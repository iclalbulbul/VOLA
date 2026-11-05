<div align="center">
  <img src="assets/vola_logo.png" alt="VOLA" width="320">

  **AI & 3D Respiratory Simulation**

  Akciğer BT görüntülerinden otonom tümör tespiti ve 3B görselleştirme
</div>

---

## Ne Yapar

VOLA, akciğer bilgisayarlı tomografi görüntülerini alıp:

1. Derin öğrenme ile **tümörü otomatik tespit eder**
2. Akciğer loblarını, hava yolunu, arter ve venleri **segmente eder**
3. Akciğeri **bronkopulmoner segmentlere** ayırır (sağ 10, sol 8)
4. Hepsini **tek bir etkileşimli 3B sahnede** birleştirir
5. Tümörün **hacmini, çapını ve bulunduğu lobu ölçer**
6. Lob segmentasyonunun **makul olup olmadığını denetler** ve şüpheliyse uyarır
7. Sonuçları **PDF rapor** olarak çıkarır

Kurulum gerektirmeyen bir masaüstü uygulamasıdır.

<div align="center">
  <img src="packaging/poster_assets/tam_arayuz.png" alt="VOLA arayüzü" width="880">
</div>

---

## Uçtan Uca Akış

```
BT görüntüsü (.nii.gz / DICOM)
        │
        ├─► 3B U-Net (eğitilmiş model) ─────────► tümör maskesi
        │
        └─► TotalSegmentator ──► 5 akciğer lobu, hava yolu, arter, ven
                    │
                    ▼
        Mesh üretimi (marching cubes + Taubin yumuşatma)
                    │
                    ▼
              tek .glb sahne dosyası
                    │
                    ▼
        Three.js ile etkileşimli 3B görüntüleme (WebGL 2.0)
```

Tümör tahmini, MONAI `Invertd` ile orijinal BT koordinat uzayına geri
çevrilir; böylece diğer yapılarla aynı sahnede doğru hizalı görünür.

---

## Özellikler

**3B Görselleştirme**
- Yarı saydam loblar içinde damar ağacı, hava yolu ve tümör
- Bronkopulmoner segmentler (S1–S10 sağ, S1–S10 sol; lingula sol üst lobda)
- Yapı bazında görünürlük / saydamlık / renk denetimi
- Kesit düzlemi ile modeli kesip içine bakma
- Sürüklenebilir, ayrılabilir panel sistemi (düzen kaydedilir)

**Ölçüm ve Raporlama**
- Tümör hacmi (cm³), en büyük çap (mm), anatomik konum, odak sayısı
- Lob hacim denetimi: rezeksiyon/atelektazi gibi durumlarda segmentasyonun
  güvenilmez olduğunu ölçüp uyarır
- Kullanıcının seçtiği açılardan görünüm yakalama
- Otomatik PDF rapor

**Diğer**
- DICOM → NIfTI dönüştürücü
- 2B kesit görüntüleme (axial / coronal / sagittal), cetvel ve işaretleme
- VR desteği (WebXR)

---

## Teknoloji

| Katman | Kullanılan |
|---|---|
| Derin öğrenme | PyTorch, MONAI (3B U-Net) |
| Segmentasyon | TotalSegmentator (nnU-Net tabanlı) |
| Mesh üretimi | scikit-image (marching cubes), PyVista |
| 3B render | Three.js r160 (WebGL 2.0) |
| Arayüz | PyQt5 |
| Raporlama | Qt PDF motoru |

Eğitim veri seti: **Medical Segmentation Decathlon — Task06_Lung**

---

## Sistem Gereksinimleri

| | Minimum | Önerilen |
|---|---|---|
| İşletim sistemi | Windows 10 (64-bit, 1809+) | Windows 11 |
| İşlemci | 4 çekirdek | 8+ çekirdek |
| **RAM** | **16 GB** | **32 GB** |
| Disk | 8 GB | 20 GB (SSD) |
| Ekran kartı | WebGL 2.0 (tümleşik yeterli) | NVIDIA 4 GB+ VRAM |
| Çözünürlük | 1280 × 800 | 1920 × 1080 |

Analiz sırasında ölçülen tepe bellek **13,6 GB**'dır (nnU-Net kayan pencere
çıkarımı). 8 GB RAM'li bilgisayarlarda sistem diske takas yapar ve analiz
çok yavaşlar. Ekran kartı zorunlu değildir ama süreyi belirler: RTX 4070'te
bir hasta **~4 dakika**, ekran kartsız **~10–30 dakika** sürer.

Ayrıntılar ve Mac/Linux durumu: **[packaging/SISTEM_GEREKSINIMLERI.md](packaging/SISTEM_GEREKSINIMLERI.md)**

---

## Kurulum

### Hazır uygulama (önerilen)

**[⬇ Son sürümü indir](https://github.com/iclalbulbul/VOLA/releases/latest)**
— `VOLA-CPU-win64.zip` (~800 MB)

ZIP'i bir klasöre çıkarıp `VOLA-CPU.exe`'ye çift tıklayın. Kurulum,
Python veya başka bir bağımlılık gerekmez.

> NVIDIA ekran kartınız varsa GPU sürümü belirgin şekilde hızlıdır; sıkıştırılmış
> hâlde 3.4 GB olduğu için GitHub'a yüklenemiyor, aşağıdaki komutla üretebilirsiniz.

### Kaynaktan çalıştırma

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python -m src.gui.app
```

### Dağıtım paketi üretme

```bash
python packaging/build_package.py                        # GPU sürümü
python packaging/build_package.py --cpu --name VOLA-CPU  # CPU sürümü
```

Betik gömülü Python'u indirir, paketleri kopyalar, başlatıcıyı derler ve
CPU sürümünde torch/torchvision ABI uyumunu otomatik doğrular.

---

## Teknik Dokümantasyon

Sistemin tamamı — veri hattı, model, çıkarım, mesh üretimi, görselleştirme,
arayüz, paketleme, optimizasyonlar ve çözülen sorunlar — ayrıntılı olarak
belgelenmiştir:

**[📐 docs/MIMARI.md](docs/MIMARI.md)**

---

## Önemli Teknik Kararlar

**Unity yerine Three.js.** 3B görüntüleme önce Unity 6 WebGL ile denendi ama
PyQt5 içinde çalıştırılamadı: PyQt5'in açık kaynak sürümü Qt 5.15 ile gelir
ve **Chromium 83** tabanlıdır; Unity 6'nın ürettiği JavaScript Chromium 85+
gerektiren operatörler (`||=`, `??=`) kullanır. Daha yeni Qt5 WebEngine
sürümleri ticari lisanslı olduğu için yükseltmek çözüm değildi. Three.js
vendor'lanarak eklendi ve uygulama internetsiz çalışıyor.

**Saydamlıkta derinlik yazımı.** Yarı saydam loblar derinlik tamponuna
yazınca içlerindeki damar ve tümör gizleniyordu; saydam materyallerde
`depthWrite` kapatıldı.

**Olmayan lobu çizen model.** Rezeksiyon geçirmiş bir hastada TotalSegmentator
çıkarılmış lobu var gibi gösterdi. Sebep nnU-Net'in yapısı: her vokseli bir
sınıfa atamak zorunda, "burada lob yok" diyemiyor. Yoğunluk ve fissür tabanlı
iki denetim denendi, ikisi de ölçümle elendi; kabul edilen yöntem hacim oranı
denetimi oldu (14 kontrol hastasında sıfır yanlış alarm).

**Segment sınırları.** Bronkopulmoner segmentler hastanın kendi bronş
dallanmasından türetilir: hava yolu iskeletleştirilir, dallanma noktalarından
kesilen parçalar bronş dalı sayılır, dallar lobun segment sayısı kadar gruba
toplanır ve parankim en yakın gruba atanır. Sınırlar yaklaşıktır — gerçek
sınırlar intersegmental venlerle belirlenir ve BT'de kesin seçilemez.

**GPU bellek yönetimi.** 3B U-Net çıkarımı GPU belleğini ayırıyor ve PyTorch
bunu sürücüye iade etmiyordu; ardından görüntüleyici aynı GPU'dan bellek
isteyince arayüz kilitleniyordu. Analiz sonrası `empty_cache()` çağrılıyor ve
analiz sırasında 3B render duraklatılıyor.

**Paketleme.** PyInstaller ile tüm bağımlılıkları paketlemek başarısız oldu.
venv kopyalamak da işe yaramadı: venv standart kütüphaneyi içermiyor, onu
sistemdeki Python'dan alıyor. Çözüm, gömülü (embeddable) Python'u dağıtıma
dahil etmek ve PyInstaller ile yalnızca küçük bir başlatıcı derlemek oldu.

---

## Bilinen Sınırlar

- CPU sürümünde segmentasyon yavaştır (hasta başına 10–30 dk)
- İlk çalıştırmada TotalSegmentator model ağırlıklarını indirir (~1–2 GB)
- VR yalnızca dış tarayıcıda çalışır (Chromium 83 WebXR desteklemiyor)
- Segment sınırları yaklaşıktır ve referans veri olmadığı için doğrulukları
  ölçülemedi; yalnızca tutarlılık göstergeleri doğrulandı
- Tümör segmentasyonu eksik kalıyor (doğrulama Dice 0,31); asıl sebep eğitim
  verisinin azlığı (63 hasta)
- Mac/Linux paketleri henüz üretilmedi (PyInstaller çapraz derleme yapamıyor)

---

## Sorumluluk Notu

Bu uygulama otomatik segmentasyon ve derin öğrenme tabanlı tümör tahmini
üretir. **Tanısal karar için hekim değerlendirmesi gereklidir.**
