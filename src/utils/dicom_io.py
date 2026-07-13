"""
DICOM okuma ve anonimleştirme kontrol yardımcıları.

OMÜ'den gerçek hasta verisi geldiğinde İLK yapılması gereken şey budur:
DICOM dosyalarının kimliksizleştirilmiş (anonymized) olduğundan emin olmak.
DICOM header'ında hasta adı, TC no, doğum tarihi gibi alanlar bulunabilir --
bunlar etik/yasal zorunluluk gereği modele verilmeden önce temizlenmeli
veya zaten temizlenmiş halde teslim alınmalıdır.
"""

import pydicom
import SimpleITK as sitk
import numpy as np


SENSITIVE_TAGS = [
    "PatientName", "PatientID", "PatientBirthDate",
    "PatientAddress", "PatientTelephoneNumbers", "InstitutionName",
]


def check_anonymization(dicom_path: str) -> dict:
    """Bir DICOM dosyasında hassas alanların dolu olup olmadığını kontrol eder.

    Dönüş: {"tag_adı": "değer_var_mı (True/False)"} sözlüğü.
    Gerçek değerleri YAZDIRMIYORUZ (hassas veri) -- sadece dolu olup olmadığını
    raporluyoruz, böylece OMÜ'den gelen verinin anonimleştirilmiş olduğunu
    kod ile doğrulayabilirsiniz.
    """
    ds = pydicom.dcmread(dicom_path, stop_before_pixels=True)
    report = {}
    for tag in SENSITIVE_TAGS:
        value = getattr(ds, tag, None)
        is_filled = value is not None and str(value).strip() not in ("", "ANONYMOUS", "ANONYMIZED")
        report[tag] = is_filled
    return report


def load_dicom_series_as_volume(series_dir: str) -> tuple[np.ndarray, tuple]:
    """Bir klasördeki DICOM serisini (tek hastanın tüm kesitleri) tek bir
    3B numpy hacmine ve voxel spacing bilgisine çevirir.

    series_dir: bir hastaya ait tüm .dcm dosyalarının bulunduğu klasör
    """
    reader = sitk.ImageSeriesReader()
    series_ids = reader.GetGDCMSeriesIDs(series_dir)

    if not series_ids:
        raise ValueError(f"'{series_dir}' içinde DICOM serisi bulunamadı.")

    dicom_names = reader.GetGDCMSeriesFileNames(series_dir, series_ids[0])
    reader.SetFileNames(dicom_names)
    image = reader.Execute()

    volume = sitk.GetArrayFromImage(image)   # (Z, Y, X) sıralı numpy array
    spacing = image.GetSpacing()             # (X, Y, Z) mm cinsinden voxel boyutu

    return volume, spacing
