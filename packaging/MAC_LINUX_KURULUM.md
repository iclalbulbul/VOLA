# VOLA — macOS ve Linux Kurulumu

> ⚠️ **Bu kurulum yolu gerçek bir Mac veya Linux makinede TEST EDİLMEMİŞTİR.**
> Betik Windows üzerinde yazıldı ve yalnızca statik olarak doğrulandı
> (ayrıntı en altta). İlk çalıştıran kişinin sorunla karşılaşması olasıdır;
> hata çıktısını paylaşırsanız düzeltilebilir.

---

## Neden Windows paketi burada çalışmıyor?

`VOLA-CPU-win64.zip` içindeki her derlenmiş bileşen Windows içindir:

| Dosya türü | Adet |
|---|---|
| `.pyd` (Windows Python uzantısı) | 899 |
| `.dll` | 429 |
| `.exe` | 29 |
| `.so` (Linux/macOS) | **0** |
| `.dylib` (macOS) | **0** |

Gömülü Python yorumlayıcısı da `python.exe`. Bu yüzden macOS ve Linux'ta
**kaynak koddan kurulum** gerekiyor.

---

## Kurulum

```bash
git clone https://github.com/iclalbulbul/VOLA.git
cd VOLA
bash packaging/install_unix.sh
```

Betik sırasıyla şunları yapar:

1. İşletim sistemini ve işlemci mimarisini tespit eder
2. Uygun Python sürümünü bulur (3.10 – 3.12)
3. Linux'ta Qt'nin ihtiyaç duyduğu sistem kütüphanelerini kontrol eder
4. Sanal ortam (`venv`) oluşturur
5. **Platforma uygun** PyTorch sürümünü kurar (aşağıya bakın)
6. Diğer bağımlılıkları ve TotalSegmentator'ı kurar
7. Her bileşeni tek tek içe aktararak kurulumu doğrular
8. `./vola` başlatıcısını ve masaüstü kısayolunu oluşturur

Kurulum sonrası:

```bash
./vola
```

Linux'ta uygulama menüsünde **VOLA** görünür; macOS'ta `VOLA.command`
dosyasına çift tıklayabilirsiniz.

---

## Platforma göre PyTorch

Betik bunu otomatik seçer, ama bilmekte fayda var:

| Platform | Kurulan | Not |
|---|---|---|
| **Linux + NVIDIA** | Güncel torch (CUDA) | `nvidia-smi` varsa seçilir |
| **Linux, ekran kartsız** | torch CPU-only | Çok daha küçük indirme |
| **Apple Silicon** (M1/M2/M3/M4) | Güncel torch | MPS (GPU) desteği var |
| **Intel Mac** | **torch 2.2.2** | PyTorch 2.3+ Intel Mac için wheel yayınlamıyor |

> **Intel Mac uyarısı:** Zorunlu olarak eski bir PyTorch sürümü kuruluyor.
> MONAI ve TotalSegmentator'ın bu sürümle uyumu doğrulanmadı. Elinizde
> seçenek varsa Apple Silicon veya Linux tercih edin.

---

## Bilinen riskler

Bunlar test edilemediği için tahmindir — gerçekte sorun çıkarabilecek yerler:

**1. Linux'ta Qt eklentisi hatası (en olası sorun)**

```
qt.qpa.plugin: Could not load the Qt platform plugin "xcb"
```

PyQt5 wheel'i Qt'yi içerir ama bazı X11 kütüphanelerini sistemden bekler.
Betik bunu kontrol edip uyarır. Çözüm:

```bash
sudo apt install -y libgl1 libegl1 libxkbcommon-x11-0 libxcb-xinerama0 \
     libxcb-icccm4 libxcb-image0 libxcb-keysyms1 libxcb-randr0 \
     libxcb-render-util0
```

**2. macOS'ta QtWebEngine ve güvenlik uyarısı**

3B görünüm QtWebEngine kullanıyor. macOS imzasız bileşenleri engelleyebilir;
"geliştirici doğrulanamadı" uyarısı çıkarsa
*Sistem Ayarları → Gizlilik ve Güvenlik*'ten izin verilmesi gerekir.

**3. Wayland (yeni Linux masaüstleri)**

Qt 5.15 Wayland'da sorun çıkarabilir. Uygulama açılmazsa:

```bash
QT_QPA_PLATFORM=xcb ./vola
```

**4. `python3-venv` eksikliği (Debian/Ubuntu)**

```bash
sudo apt install python3-venv
```

---

## Dağıtılabilir paket (kurulum gerektirmeyen) üretmek

Windows'taki `VOLA.exe` gibi tek klasörlük bir paket üretmek için
`packaging/build_package.py` uyarlanmalıdır. Windows'a özel iki yeri var:

- **Gömülü Python:** python.org yalnızca Windows için "embeddable" dağıtım
  yayınlıyor. macOS/Linux'ta karşılığı
  [python-build-standalone](https://github.com/astral-sh/python-build-standalone)
  projesidir; indirme adresi ve arşiv yapısı farklıdır.
- **Başlatıcı:** `packaging/launcher.py` `pythonw.exe` arıyor ve Windows'a
  özgü `CREATE_NO_WINDOW` bayrağını kullanıyor. Unix'te bunların karşılığı
  yok, sade bir shell betiği yeterli olur.

**Bu iş, hedef platformda fiziksel bir makine gerektirir.** PyInstaller
çapraz derleme yapamaz; Linux paketi Linux'ta, macOS paketi macOS'ta
üretilmelidir. macOS'ta ayrıca dağıtım için imzalama (codesign) ve
noterleme (notarization) gerekebilir.

---

## Bu betik nasıl doğrulandı?

Gerçek bir Mac/Linux makine olmadığı için yapılabilenler:

| Kontrol | Sonuç |
|---|---|
| `bash -n` sözdizimi denetimi | ✅ geçti |
| macOS'un bash 3.2'siyle uyum (bash 4+ özelliği yok) | ✅ doğrulandı |
| Gömülü Python doğrulama bloğunun sözdizimi | ✅ geçti |
| Gömülü Python bloğunun **gerçekten çalışması** | ✅ Windows venv'inde tüm bileşenler yüklendi |
| Desteklenmeyen platformda düzgün hata vermesi | ✅ Windows'ta doğru mesajla durdu |
| `find_python` sürüm seçimi | ✅ Python 3.11.9'u doğru buldu |
| `requirements.txt` torch filtresi | ✅ 1 torch satırı çıkarıldı, 15 paket kaldı |

**Doğrulanamayanlar:** gerçek kurulum akışı, PyTorch'un platforma göre
inmesi, Qt'nin açılması, uygulamanın çalışması, TotalSegmentator'ın o
platformlarda segmentasyon yapması.
