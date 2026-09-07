Akciğer BT görüntülerinden otonom tümör tespiti ve 3B görselleştirme yapan
masaüstü uygulamasının ilk yayınlanan sürümü.

## İndirme — hangisini seçmeliyim?

**VOLA-CPU-win64.zip** (~800 MB) — her Windows 64-bit bilgisayarda çalışır.
Ekran kartı gerektirmez; hastane, ofis ve dizüstü bilgisayarlar için uygundur.

> **NVIDIA ekran kartınız varsa:** GPU hızlandırmalı sürüm sıkıştırılmış hâlde
> bile 3.4 GB olduğu için GitHub'ın 2 GB dosya sınırına sığmıyor ve buraya
> yüklenemiyor. Kaynak koddan tek komutla üretebilirsiniz:
> ```
> python packaging/build_package.py
> ```
> GPU sürümü segmentasyonu belirgin şekilde hızlandırır (dakikalar / saatler yerine).

## Sistem gereksinimleri

| | Minimum | Önerilen |
|---|---|---|
| İşletim sistemi | Windows 10 (64-bit, 1809+) | Windows 11 |
| **RAM** | **16 GB** | **32 GB** |
| Disk | 8 GB boş | 20 GB (SSD) |
| Ekran kartı | WebGL 2.0 (tümleşik yeterli) | NVIDIA 4 GB+ VRAM |
| Çözünürlük | 1280 × 800 | 1920 × 1080 |

Analiz sırasında ölçülen tepe bellek **13,6 GB**'dır. **8 GB RAM'li
bilgisayarlarda** sistem diske takas yapar ve analiz çok yavaşlar — kurulumdan
önce hedef bilgisayarın belleğini kontrol edin.

Süre: NVIDIA ekran kartıyla hasta başına ~4 dakika, ekran kartsız ~10–30 dakika.

> **Yalnızca Windows.** Mac ve Linux paketleri henüz üretilmedi; kaynak kod bu
> platformlarda çalışır ama paket o platformda üretilmelidir.

## Kurulum

1. ZIP dosyasını indirin
2. Bir klasöre **tamamen** çıkarın
3. İçindeki `VOLA-CPU.exe` (veya `VOLA.exe`) dosyasına çift tıklayın

Kurulum gerekmez. Python veya başka bir bağımlılık yüklemenize gerek yoktur —
her şey pakette gelir.

> **Önemli:** ZIP'ten çıkan klasörün içindeki `python\`, `src\`, `configs\`,
> `assets\` klasörlerini silmeyin veya taşımayın. Başlatıcı onları kendi
> yanında arar.

## İlk çalıştırma

- Açılış ekranı görünür; **ilk açılış 30–60 saniye sürebilir**
- İlk kez "Detaylı Sahne Oluştur" kullanıldığında TotalSegmentator model
  ağırlıklarını indirir (**~1–2 GB, tek seferlik, internet gerekir**).
  Sonraki kullanımlarda çevrimdışı çalışır.

## Neler var

**Analiz**
- 3B U-Net ile otonom tümör tespiti
- 5 akciğer lobu, hava yolu, arter ve ven segmentasyonu (TotalSegmentator)
- DICOM → NIfTI dönüştürücü

**3B Görselleştirme**
- Yarı saydam loblar içinde damar ağacı, hava yolu ve tümör
- Yapı bazında görünürlük / saydamlık / renk denetimi
- Kesit düzlemi ile modeli kesip içine bakma
- Sürüklenebilir panel sistemi (düzen kaydedilir)
- VR desteği (WebXR — bilgisayara bağlı başlık gerekir)

**Ölçüm ve Raporlama**
- Tümör hacmi, en büyük çap, bulunduğu lob, odak sayısı
- İstenen açılardan görünüm yakalama
- Otomatik PDF rapor

**2B Kesitler**
- Axial / coronal / sagittal görünüm, cetvel ve işaretleme, kontrast ayarı

## Bilinen sınırlar

- CPU sürümünde segmentasyon yavaştır (hasta başına 10–30 dakika)
- VR yalnızca dış tarayıcıda çalışır (uygulama içi motor WebXR desteklemiyor)
- Yalnızca Windows 64-bit; Mac ve Linux paketleri henüz üretilmedi

## Sorun giderme

**Uygulama açılmıyor gibi görünüyor** — İlk açılış 30–60 saniye sürer, açılış
ekranı çıkana kadar bekleyin.

**Analiz sırasında 3B görünüm donuyor** — Normaldir; ekran kartı analize
ayrılır, analiz bitince kendiliğinden döner.

**Panelleri karıştırdım** — Üstteki "Varsayılan Görünüm" düğmesi düzeni sıfırlar.

---

Bu uygulama otomatik segmentasyon ve derin öğrenme tabanlı tümör tahmini
üretir. **Tanısal karar için hekim değerlendirmesi gereklidir.**
