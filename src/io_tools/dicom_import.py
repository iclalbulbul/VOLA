"""DICOM ve diğer tıbbi görüntü formatlarını .nii.gz'ye dönüştürür.

Hastanelerden gelen BT görüntüleri neredeyse her zaman DICOM serisi
(klasör dolusu .dcm dosyası) hâlinde olur. Uygulamanın çıkarım hattı ise
NIfTI (.nii / .nii.gz) bekliyor. Bu modül aradaki köprüyü kurar.

İki yol var:
  - Klasör  -> dicom2nifti ile seri(ler) dönüştürülür
  - Tek dosya -> SimpleITK ile okunup yazılır (.dcm, .nrrd, .mha, .mhd ...)

Yeni bağımlılık gerekmez; her iki kütüphane de projede zaten mevcut.
"""

from __future__ import annotations

import os
import shutil
import tempfile


SINGLE_FILE_SUFFIXES = (".dcm", ".ima", ".nrrd", ".nhdr", ".mha", ".mhd", ".nii", ".gz")


def _unique_path(path: str) -> str:
    """Var olan bir dosyanın üzerine yazmamak için sonuna sayı ekler."""
    if not os.path.exists(path):
        return path

    stem = path[:-7] if path.endswith(".nii.gz") else os.path.splitext(path)[0]
    suffix = ".nii.gz" if path.endswith(".nii.gz") else os.path.splitext(path)[1]
    index = 2
    while os.path.exists(f"{stem}_{index}{suffix}"):
        index += 1
    return f"{stem}_{index}{suffix}"


def convert_directory(dicom_dir: str, output_dir: str, progress=None) -> list:
    """Bir klasördeki DICOM serilerini .nii.gz'ye çevirir.

    Klasörde birden fazla seri (örn. farklı pencereleme, farklı kesit
    kalınlığı) bulunabilir; hepsi dönüştürülür ve liste hâlinde döner.
    """
    import dicom2nifti

    os.makedirs(output_dir, exist_ok=True)

    if progress:
        progress("DICOM serileri okunuyor...")

    # dicom2nifti çıktı klasörüne doğrudan yazıyor. Önceden orada bulunan
    # dosyalarla karışmasın diye geçici bir klasöre yazıp sonra taşıyoruz.
    with tempfile.TemporaryDirectory(prefix="vola_dicom_") as staging:
        dicom2nifti.convert_directory(
            dicom_dir, staging, compression=True, reorient=True
        )

        produced = sorted(
            name for name in os.listdir(staging) if name.endswith((".nii.gz", ".nii"))
        )
        if not produced:
            raise RuntimeError(
                "Bu klasörde dönüştürülebilir bir DICOM serisi bulunamadı.\n\n"
                "Kontrol edin:\n"
                "  • Klasör gerçekten DICOM dosyaları içeriyor mu?\n"
                "  • Seri tek bir hastaya/incelemeye mi ait?"
            )

        # dicom2nifti dosyayı seri açıklamasından (SeriesDescription) adlandırır.
        # Bu etiket boşsa "none.nii.gz" gibi anlamsız bir ad üretiyor; böyle
        # durumlarda kaynak klasörün adına düşüyoruz.
        fallback = os.path.basename(os.path.normpath(dicom_dir)) or "seri"

        results = []
        for index, name in enumerate(produced, start=1):
            if progress:
                progress(f"Yazılıyor ({index}/{len(produced)}): {name}")

            stem = name[:-7] if name.endswith(".nii.gz") else os.path.splitext(name)[0]
            if stem.lower() in ("none", "unknown", "", "no_series_description"):
                stem = fallback if len(produced) == 1 else f"{fallback}_{index}"

            target = _unique_path(os.path.join(output_dir, f"{stem}.nii.gz"))
            shutil.move(os.path.join(staging, name), target)
            results.append(target)

    return results


def convert_file(input_path: str, output_dir: str, progress=None) -> list:
    """Tek bir görüntü dosyasını .nii.gz'ye çevirir."""
    import SimpleITK as sitk

    os.makedirs(output_dir, exist_ok=True)
    if progress:
        progress(f"Okunuyor: {os.path.basename(input_path)}")

    image = sitk.ReadImage(input_path)

    stem = os.path.basename(input_path)
    for suffix in (".nii.gz", ".nii", ".dcm", ".ima", ".nrrd", ".nhdr", ".mha", ".mhd"):
        if stem.lower().endswith(suffix):
            stem = stem[: -len(suffix)]
            break

    target = _unique_path(os.path.join(output_dir, f"{stem}.nii.gz"))
    if progress:
        progress(f"Yazılıyor: {os.path.basename(target)}")
    sitk.WriteImage(image, target, useCompression=True)
    return [target]


def convert(source: str, output_dir: str, progress=None) -> list:
    """Klasör ya da dosya fark etmeksizin dönüştürür; üretilen yolları döner."""
    if os.path.isdir(source):
        return convert_directory(source, output_dir, progress)
    return convert_file(source, output_dir, progress)


def describe(path: str) -> str:
    """Dönüştürülen görüntünün kısa özeti (boyut, voxel aralığı)."""
    try:
        import nibabel as nib

        image = nib.load(path)
        shape = "×".join(str(int(v)) for v in image.shape[:3])
        zooms = image.header.get_zooms()[:3]
        spacing = "×".join(f"{float(z):.2f}" for z in zooms)
        return f"{shape} voxel · {spacing} mm"
    except Exception:
        return ""
