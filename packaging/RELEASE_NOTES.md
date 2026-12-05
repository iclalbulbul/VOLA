Akciğer BT görüntülerinden otonom tümör tespiti ve 3B görselleştirme yapan
masaüstü uygulaması.

## İndirme — hangisini seçmeliyim?

**VOLA-CPU-win64.zip** (~800 MB) — her Windows 64-bit bilgisayarda çalışır.
Ekran kartı gerektirmez. Tek dosya, indir ve çıkar.

**VOLA-GPU-win64.zip.001 / .002 / .003** (~3,2 GB, üç parça) — NVIDIA ekran
kartı olanlar için. Segmentasyonu belirgin şekilde hızlandırır: hasta başına
~4 dakika, CPU sürümünde 10–30 dakika.

> GPU sürümü neden parçalı? GitHub release varlıkları için dosya başına üst
> sınır 2 GB, paket ise 3,2 GB. Parçalar indirilip birleştirildiğinde ortaya
> orijinal dosyanın birebir aynısı çıkar.

### GPU parçalarını birleştirme

1. **Üç parçayı da** (`.001`, `.002`, `.003`) ve `VOLA-GPU-win64_BIRLESTIR.bat`
   dosyasını **aynı klasöre** indirin
2. `VOLA-GPU-win64_BIRLESTIR.bat` dosyasına çift tıklayın
3. Betik parçaları birleştirir ve SHA-256 ile doğrular; "DOĞRULANDI" yazmasını
   bekleyin
4. Oluşan `VOLA-GPU-win64.zip` dosyasını çıkarın, parçaları silebilirsiniz

Elle yapmak isterseniz, komut satırında aynı klasörde:

```
copy /b VOLA-GPU-win64.zip.001 + VOLA-GPU-win64.zip.002 + VOLA-GPU-win64.zip.003 VOLA-GPU-win64.zip
```

## Sistem gereksinimleri

| | Minimum | Önerilen |
|---|---|---|
| İşletim sistemi | Windows 10 (64-bit, 1809+) | Windows 11 |
| **RAM** | **16 GB** | **32 GB** |
| Disk | 8 GB boş (GPU: 20 GB) | SSD |
| Ekran kartı | WebGL 2.0 (tümleşik yeterli) | NVIDIA 4 GB+ VRAM |
| Çözünürlük | 1280 × 800 | 1920 × 1080 |

Analiz sırasında ölçülen tepe bellek **13,6 GB**'dır. **8 GB RAM'li
bilgisayarlarda** sistem diske takas yapar ve analiz çok yavaşlar.

> **Yalnızca Windows.** Mac ve Linux paketleri üretilmedi; kaynak kod bu
> platformlarda çalışır ama paket o platformda üretilmelidir.

## Kurulum

1. ZIP dosyasını bir klasöre **tamamen** çıkarın
2. İçindeki `VOLA.exe` (veya `VOLA-CPU.exe`) dosyasına çift tıklayın

Kurulum gerekmez; Python ve bağımlılıklar pakette gelir.

> **Önemli:** çıkan klasördeki `python\`, `src\`, `configs\`, `assets\`
> klasörlerini silmeyin veya taşımayın.

## İlk çalıştırma

- Açılış ekranı görünür; **ilk açılış 30–60 saniye sürebilir**
- İlk analizde TotalSegmentator model ağırlıklarını indirir
  (**~1–2 GB, tek seferlik, internet gerekir**). Sonrasında çevrimdışı çalışır.

## Nasıl kullanılır

Tek tuş: **"Detaylı Sahne Oluştur"**. Görüntü seçin — NIfTI (`.nii`, `.nii.gz`),
DICOM serisi (klasördeki herhangi bir `.dcm`), NRRD veya MHA. Gereken
dönüştürme kendiliğinden yapılır, 2B kesitler de otomatik üretilir.

## Neler var

**Analiz**
- 3B U-Net ile otonom tümör tespiti; konum **lob ve segment** olarak raporlanır
  (örn. "Sağ Alt Lob — S7")
- Bronkopulmoner segmentler: sağda 10, solda 8 — hastanın kendi bronş
  dallanmasından türetilir
- Hava yolu, arter ve ven; damar maskeleri görüntüye oturtulur
- **Lob hacim denetimi:** saptanamayan lob modelden çıkarılır ve dokusu komşu
  loba dahil edilir (rezeksiyon geçirmiş hastalarda olmayan lob çizilmez)

**3B Görselleştirme**
- Yapılar gruplar hâlinde yönetilir; dört görünüm önayarı
- Kesit düzlemi, sürüklenebilir paneller, VR (WebXR, dış tarayıcı)

**Ölçüm ve Raporlama**
- Tümör hacmi, en büyük çap, bulunduğu segment, odak sayısı
- Lob hacim denetimi tablosu ve uyarıları
- Otomatik PDF rapor, istenen açılardan görünüm yakalama

**2B Kesitler** — axial / coronal / sagittal, cetvel, işaretleme, kontrast

## Başarım

13 hastalık doğrulama setinde ölçülen değerler:

| Metrik | Değer |
|---|---|
| Dice / F1 | 0,42 |
| Lezyon tespit oranı | %81 |
| Hasta başına yanlış pozitif odak | 2,5 |

> Bu rakam doğrulama setinde seçilen eşiklerle ölçüldüğü için iyimserdir;
> dürüst tahmin 0,40 civarındadır. Ayrıntı: `docs/MIMARI.md` §25.

## Bilinen sınırlar

- Tümör segmentasyonunun doğruluğu sınırlıdır; asıl kısıt 63 hastalık eğitim
  setidir
- Segment sınırları **yaklaşıktır**; referans veri olmadığı için doğruluğu
  ölçülememiştir
- Arter/ven ayrımı ortalamada doğrulanmıştır, tek tek damar düzeyinde değil
- CPU sürümünde segmentasyon yavaştır (hasta başına 10–30 dakika)
- VR yalnızca dış tarayıcıda çalışır

## Sorun giderme

**Açılmıyor gibi görünüyor** — ilk açılış 30–60 saniye sürer.

**Analiz sırasında 3B görünüm donuyor** — normaldir; ekran kartı analize
ayrılır, analiz bitince kendiliğinden döner.

**Panelleri karıştırdım** — üstteki "Varsayılan Görünüm" düğmesi sıfırlar.

---

Bu uygulama otomatik segmentasyon ve derin öğrenme tabanlı tümör tahmini
üretir. **Tanısal karar için hekim değerlendirmesi gereklidir.**
