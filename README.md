# Akciğer BT — Otonom Tümör Segmentasyonu ve 3B Simülasyon Sistemi

## Proje Mimarisi

```
BT (DICOM/NIfTI)
      │
      ▼
[1] Ön İşleme (src/data/preprocessing.py)
      │  - HU normalizasyonu, resampling, kırpma
      ▼
[2] Çok Yapılı Segmentasyon (src/models/)
      │  - Akciğer parankimi
      │  - Hava yolları
      │  - Damarlar
      │  - Tümör  ← otonom tespit burada
      ▼
[3] Mesh Üretimi (src/visualization/mesh_export.py)
      │  - Marching Cubes → .stl / .obj / .glb
      ▼
[4a] PyVista/VTK render        [4b] Unity import (ileride)
      (hızlı doğrulama)          (gerçekçi/etkileşimli sunum)
```

## Klasör Yapısı

```
lung_ct_project/
├── configs/
│   └── config.yaml          # tüm yollar, hiperparametreler
├── data/
│   ├── raw/                 # indirilen ham veri (LUNA16, Decathlon, OMÜ) buraya
│   └── processed/           # ön işlenmiş NIfTI dosyaları
├── src/
│   ├── data/
│   │   ├── preprocessing.py # MONAI transform pipeline
│   │   └── dataset.py       # Dataset/DataLoader tanımları
│   ├── models/
│   │   └── unet3d.py        # 3D U-Net model tanımı (MONAI tabanlı)
│   ├── training/
│   │   └── train.py         # eğitim döngüsü
│   ├── visualization/
│   │   ├── mesh_export.py   # segmentasyon maskesi → 3B mesh
│   │   └── scene_render.py  # çoklu-yapı PyVista sahnesi
│   └── utils/
│       └── dicom_io.py      # DICOM okuma/anonimleştirme kontrolü
└── outputs/
    ├── checkpoints/         # eğitilmiş model ağırlıkları
    └── meshes/              # dışa aktarılan 3B mesh dosyaları
```

## Kurulum (VS Code + Windows/Linux, RTX 4070)

```bash
# 1) Sanal ortam
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux/Mac

# 2) Kütüphaneler
pip install -r requirements.txt

# 3) CUDA kontrolü
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

RTX 4070 (12 GB VRAM) için `config.yaml` içinde `patch_size: [96, 96, 96]` ve
`batch_size: 2` ile başlamanızı öneririm — bellek yetmezse patch boyutunu düşürün.

## Veri Kaynakları (henüz veri yokken başlangıç için)

| Kaynak | İçerik | Kullanım amacı |
|---|---|---|
| [LUNA16](https://luna16.grand-challenge.org/Data/) | 888 BT, nodül konumları + akciğer maskeleri | Akciğer/nodül ön-eğitim |
| [Medical Segmentation Decathlon — Task06_Lung](http://medicaldecathlon.com/) | 63 hasta, gerçek tümör segmentasyon etiketi | Tümör segmentasyon ön-eğitim (en kritik set, çünkü piksel-seviye tümör maskesi içeriyor) |
| [LIDC-IDRI (TCIA)](https://www.cancerimagingarchive.net/collection/lidc-idri/) | 1018 BT, 4 radyolog nodül anotasyonu | Daha büyük ölçekli ön-eğitim / doğrulama |
| OMÜ verisi | Gerçek klinik veri | Fine-tuning (ince ayar) — asıl hedef veri |

Not: Bu veri setleri büyük boyutlu olduğu için indirmeyi kendi bilgisayarınızda
(okul/ev interneti ile) yapmanız gerekiyor. `data/raw/` klasörüne indirdikten sonra
`config.yaml`'daki yolları güncelleyin, kod tarafı hazır.

## Önerilen Çalışma Sırası

1. `pip install -r requirements.txt` ile ortamı kur, GPU'yu doğrula
2. Medical Decathlon Task06_Lung'ı indir (63 vaka, göreceli küçük — ~7GB), `data/raw/Task06_Lung/` altına koy
3. `src/data/preprocessing.py` içindeki transform pipeline'ı küçük bir örnek üzerinde test et
4. `src/models/unet3d.py` ile modeli kur, `src/training/train.py` ile ilk deneme eğitimini (az epoch) çalıştır
5. Eğitilen modelin çıktısını `src/visualization/mesh_export.py` ile mesh'e çevir
6. `src/visualization/scene_render.py` ile PyVista'da görselleştir
7. OMÜ verisi geldiğinde aynı pipeline'ı fine-tuning için kullan

## PyInstaller Paketleme Notu

PyInstaller ile oluşturulan `LungViewer` paketinde tümör tahmin modeli
(`outputs/checkpoints/best_model.pth`) pakete dahil edilir ve bu model için
internet bağlantısı gerekmez.

`Detaylı Sahne Oluştur` özelliğinin ilk kullanımında TotalSegmentator
modellerini indirmek için internet bağlantısı gerekir. İndirme birkaç dakika
sürebilir. Modeller kullanıcının standart önbellek klasörüne
(`%USERPROFILE%\\.totalsegmentator`) kaydedilir. Sonraki kullanımlarda tekrar
indirme yapılmaz.

PyInstaller `--onedir` çıktısı `dist/LungViewer/` klasörünün tamamıdır; yalnızca
`LungViewer.exe` dosyasını tek başına taşımayın.
