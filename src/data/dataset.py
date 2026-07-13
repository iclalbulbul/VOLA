"""
Dataset/DataLoader kurulumu.

Medical Segmentation Decathlon (Task06_Lung) formatı şu şekildedir:

    Task06_Lung/
    ├── imagesTr/lung_001.nii.gz   <- BT görüntüsü
    ├── labelsTr/lung_001.nii.gz   <- aynı isimli, piksel-seviye tümör maskesi
    └── dataset.json                <- eğitim/test dosya listesi

Bu script, imagesTr ve labelsTr klasörlerini eşleştirip MONAI Dataset'ine
verecek {"image": ..., "label": ...} sözlük listesini oluşturur.
"""

import os
import glob
from sklearn.model_selection import train_test_split
from monai.data import CacheDataset, DataLoader

from src.data.preprocessing import get_train_transforms, get_val_transforms


def build_data_dicts(images_dir: str, labels_dir: str) -> list[dict]:
    """imagesTr/labelsTr klasörlerinden {"image", "label"} çiftleri listesi üretir."""
    image_paths = sorted(glob.glob(os.path.join(images_dir, "*.nii.gz")))
    data_dicts = []
    for img_path in image_paths:
        fname = os.path.basename(img_path)
        label_path = os.path.join(labels_dir, fname)
        if os.path.exists(label_path):
            data_dicts.append({"image": img_path, "label": label_path})
        else:
            print(f"[UYARI] Etiket bulunamadı, atlanıyor: {fname}")
    return data_dicts


def get_dataloaders(cfg: dict, val_split: float = 0.2, seed: int = 42):
    """config.yaml'dan yolları okuyup train/val DataLoader'ları döndürür."""
    data_dicts = build_data_dicts(cfg["paths"]["images_dir"], cfg["paths"]["labels_dir"])

    if len(data_dicts) == 0:
        raise FileNotFoundError(
            "Veri bulunamadı. config.yaml -> paths.images_dir / labels_dir yollarını "
            "kontrol edin; henüz veri indirilmediyse README.md'deki veri kaynaklarına bakın."
        )

    train_files, val_files = train_test_split(data_dicts, test_size=val_split, random_state=seed)

    train_tf = get_train_transforms(cfg["preprocessing"])
    val_tf = get_val_transforms(cfg["preprocessing"])

    # CacheDataset: dönüşümleri bir kez yapıp bellekte/diskte tutar, sonraki
    # epoch'larda tekrar tekrar hesaplamaz -> eğitim ciddi hızlanır.
    train_ds = CacheDataset(data=train_files, transform=train_tf, cache_rate=0.25, num_workers=2)
    val_ds = CacheDataset(data=val_files, transform=val_tf, cache_rate=0.25, num_workers=2)

    train_loader = DataLoader(
        train_ds, batch_size=cfg["training"]["batch_size"], shuffle=True, num_workers=4
    )
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=2)

    return train_loader, val_loader
