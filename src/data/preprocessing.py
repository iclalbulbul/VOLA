"""
Ön işleme (preprocessing) pipeline.

BT görüntüsü ham haliyle doğrudan modele verilmez; önce standart bir forma
getirilir.çünkü birden farklı yöntemde bt görüntüleri olabilir. Burada MONAI'nin hazır transform'ları kullanılıyor:

  1) LoadImaged        -> NIfTI/DICOM dosyasını oku
  2) EnsureChannelFirst -> kanal boyutunu PyTorch'un beklediği sıraya getir
  3) Spacingd           -> tüm hastaları AYNI voxel aralığına (mm) getir
                           (farklı cihazlarda farklı çözünürlükte çekim olur,
                           model için standartlaştırmak şart)
  4) ScaleIntensityRanged -> Hounsfield Unit değerlerini 0-1 aralığına sıkıştır
                              (akciğer penceresi: -1000 ile 400 HU arası)
  5) CropForegroundd     -> boş/siyah alanları kırp, sadece vücut kalsın
  6) RandCropByPosNegLabeld -> eğitim sırasında rastgele patch (parça) örnekle
                                 (tüm hacmi GPU'ya sığdırmak yerine)
"""

from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    Spacingd,
    ScaleIntensityRanged,
    CropForegroundd,
    RandCropByPosNegLabeld,
    RandFlipd,
    RandRotate90d,
    ToTensord,
)


def get_train_transforms(cfg: dict) -> Compose:
    """Eğitim sırasında kullanılacak transform zincirini döndürür.

    cfg: config.yaml'dan okunan 'preprocessing' bölümü.
    """
    spacing = cfg["target_spacing"]
    hu_min = cfg["hu_window_min"]
    hu_max = cfg["hu_window_max"]
    patch = cfg["patch_size"]

    return Compose([
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys=["image", "label"]),
        Spacingd(
            keys=["image", "label"],
            pixdim=spacing,
            mode=("bilinear", "nearest"),  # görüntü için yumuşak, maske için en-yakın-komşu
        ),
        ScaleIntensityRanged(
            keys=["image"],
            a_min=hu_min, a_max=hu_max,
            b_min=0.0, b_max=1.0,
            clip=True,
        ),
        CropForegroundd(keys=["image", "label"], source_key="image"),
        RandCropByPosNegLabeld(
            keys=["image", "label"],
            label_key="label",
            spatial_size=patch,
            pos=2, neg=1,          # tümör bölgesinden 2x daha sık örnekle (sınıf dengesizliği için)
            num_samples=4,
        ),
        RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
        RandRotate90d(keys=["image", "label"], prob=0.5, max_k=3),
        ToTensord(keys=["image", "label"]),
    ])


def get_val_transforms(cfg: dict) -> Compose:
    """Doğrulama/test sırasında augmentasyon YOK — sadece standartlaştırma."""
    spacing = cfg["target_spacing"]
    hu_min = cfg["hu_window_min"]
    hu_max = cfg["hu_window_max"]

    return Compose([
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys=["image", "label"]),
        Spacingd(keys=["image", "label"], pixdim=spacing, mode=("bilinear", "nearest")),
        ScaleIntensityRanged(keys=["image"], a_min=hu_min, a_max=hu_max, b_min=0.0, b_max=1.0, clip=True),
        CropForegroundd(keys=["image", "label"], source_key="image"),
        ToTensord(keys=["image", "label"]),
    ])

def get_inference_transforms(cfg: dict) -> Compose:
    """Kullanıcının kendi yüklediği, etiketi OLMAYAN BT görüntüleri için.

    get_val_transforms'tan farkı: sadece 'image' anahtarını işler, 'label'
    beklemez -- çünkü gerçek kullanımda (bir doktorun yeni bir hastanın BT'sini
    yüklemesi) henüz bir "doğru cevap" maskesi yoktur, onu biz üreteceğiz.
    """
    spacing = cfg["target_spacing"]
    hu_min = cfg["hu_window_min"]
    hu_max = cfg["hu_window_max"]

    return Compose([
        LoadImaged(keys=["image"]),
        EnsureChannelFirstd(keys=["image"]),
        Spacingd(keys=["image"], pixdim=spacing, mode="bilinear"),
        ScaleIntensityRanged(keys=["image"], a_min=hu_min, a_max=hu_max, b_min=0.0, b_max=1.0, clip=True),
        CropForegroundd(keys=["image"], source_key="image"),
        ToTensord(keys=["image"]),
    ])

def get_inference_transforms_full(cfg: dict) -> Compose:
    """Tam-hacim tahmin için: CropForegroundd YOK, böylece boyut değişimi
    sadece Spacingd'den kaynaklanır ve geri çevirmesi basit bir oran
    hesabıyla (zoom) yapılabilir -- MONAI'nin kırılgan Invertd mekanizmasına
    ihtiyaç duymadan.
    """
    spacing = cfg["target_spacing"]
    hu_min = cfg["hu_window_min"]
    hu_max = cfg["hu_window_max"]

    return Compose([
        LoadImaged(keys=["image"]),
        EnsureChannelFirstd(keys=["image"]),
        Spacingd(keys=["image"], pixdim=spacing, mode="bilinear"),
        ScaleIntensityRanged(keys=["image"], a_min=hu_min, a_max=hu_max, b_min=0.0, b_max=1.0, clip=True),
        ToTensord(keys=["image"]),
    ])