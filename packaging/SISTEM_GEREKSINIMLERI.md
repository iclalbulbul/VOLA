# VOLA — Sistem Gereksinimleri

Aşağıdaki değerler **gerçek bir analiz çalıştırılarak ölçülmüştür**
(Medical Segmentation Decathlon `lung_003`, 94 MB, 512×512×288 voxel).
Ölçüm makinesi: NVIDIA RTX 4070 Laptop (8 GB VRAM), 32 GB RAM,
24 fiziksel çekirdek, Windows 11.

---

## Minimum

Uygulama çalışır, ancak analiz yavaştır.

| Bileşen | Gereksinim |
|---|---|
| İşletim sistemi | **Windows 10 (64-bit, sürüm 1809+) veya Windows 11** |
| İşlemci | 4 çekirdekli x86-64 (Intel Core i5 / AMD Ryzen 5 sınıfı) |
| **Bellek (RAM)** | **16 GB** |
| Boş disk alanı | **8 GB** |
| Ekran kartı | WebGL 2.0 destekleyen tümleşik grafik (Intel HD 5000+ / AMD Vega) |
| Ekran çözünürlüğü | **1280 × 800** |
| İnternet | Yalnızca ilk kullanımda (model indirme, ~1,6 GB) |

## Önerilen

Rahat ve hızlı kullanım için.

| Bileşen | Öneri |
|---|---|
| İşletim sistemi | Windows 11 (64-bit) |
| İşlemci | 8+ çekirdekli (Intel Core i7 / AMD Ryzen 7 veya üzeri) |
| **Bellek (RAM)** | **32 GB** |
| Boş disk alanı | 20 GB (SSD) |
| Ekran kartı | **NVIDIA, 4 GB+ VRAM**, güncel sürücü (CUDA destekli) |
| Ekran çözünürlüğü | 1920 × 1080 veya üzeri |

---

## Neden 16 GB RAM?

Ölçülen **tepe bellek kullanımı: 13,6 GB**. Bu, TotalSegmentator'ın nnU-Net
tabanlı segmentasyon ağının kayan pencere (sliding window) çıkarımından
kaynaklanır — BT hacmi parça parça işlenirken çok sayıda büyük ara tensör
bellekte tutulur.

- **8 GB RAM'li bilgisayarlarda** işletim sistemi diske takas (swap) yapmaya
  başlar; analiz tamamlanabilir ama **çok yavaşlar** ve sistem donuklaşır.
- 16 GB sınırdadır: analiz sırasında başka ağır uygulama açık olmamalıdır.
- 32 GB rahat çalışma sağlar.

> **Hastane ve ofis bilgisayarları için not:** Bu makinelerde 8 GB RAM
> yaygındır. Kurulumdan önce hedef bilgisayarın belleğini kontrol edin.

## Disk alanı nereye gidiyor?

| Öğe | Boyut |
|---|---|
| Uygulama (CPU sürümü, açılmış) | 3,0 GB |
| Uygulama (GPU sürümü, açılmış) | 6,9 GB |
| TotalSegmentator model ağırlıkları | **1,6 GB** (ilk kullanımda indirilir) |
| Hasta başına üretilen çıktı | ~250 MB (mesh + .glb sahne) |

Minimum 8 GB, CPU sürümü + modeller + birkaç hasta içindir.

## Ekran kartı gerçekten gerekli mi?

**Hayır, zorunlu değil** — ancak süreyi belirleyen ana etkendir.

| Donanım | Bir hasta için analiz süresi |
|---|---|
| NVIDIA RTX 4070 Laptop | **~4 dakika** (ölçüldü: 248 sn) |
| Ekran kartsız (yalnızca CPU) | **~10–30 dakika** (tahmin) |

3B görselleştirme için ise **WebGL 2.0 desteği yeterlidir**; tümleşik grafik
kartları bunu karşılar. Segmentasyon sırasında ölçülen VRAM kullanımı yalnızca
1,33 GB'dır, yani 4 GB'lık bir ekran kartı fazlasıyla yeterlidir.

> CPU süresi ölçülmemiş, TotalSegmentator'ın tipik başarımına dayalı bir
> tahmindir. CPU sürümüyle gerçek ölçüm yapıldığında bu satır güncellenmelidir.

## Ekran çözünürlüğü

Arayüzün ölçülen minimum boyutu **1122 × 702 piksel**'dir. Bunun altındaki
çözünürlüklerde paneller sığmaz. 1280 × 800 alt sınır, 1920 × 1080 rahat
kullanım sağlar.

Paneller sürüklenip yeniden düzenlenebildiği için küçük ekranlarda
kullanılmayan panelleri kapatmak (**Paneller ▾** menüsü) yer kazandırır.

---

## Mac ve Linux

**Mevcut paketler yalnızca Windows'ta çalışır.** Paket içeriği:

| Dosya türü | Adet |
|---|---|
| `.pyd` (Windows Python uzantısı) | 899 |
| `.dll` (Windows kütüphanesi) | 429 |
| `.exe` | 29 |
| `.so` (Linux/macOS) | **0** |
| `.dylib` (macOS) | **0** |

PyTorch, PyQt5, NumPy, SciPy gibi bileşenlerin tamamı Windows için
derlenmiştir; gömülü Python yorumlayıcısı da `python.exe`'dir.

**Kaynak kod taşınabilir.** Kodda Windows'a özel bir bağımlılık yoktur
(koyu başlık çubuğu gibi platforma özgü kısımlar `sys.platform` kontrolüyle
atlanır). Mac/Linux'ta çalıştırmak için:

```bash
python -m venv venv
pip install -r requirements.txt
python -m src.gui.app
```

Dağıtılabilir paket üretmek için `packaging/build_package.py` uyarlanmalıdır
(gömülü Python indirme adresi ve `.exe` uzantıları). **Bu iş, o platformda
fiziksel bir makine gerektirir** — PyInstaller çapraz derleme yapamaz.
