"""
TotalSegmentator çıktısını (arter/ven/kalp) okuyup bizim mesh_export.py
pipeline'ımıza uygun hale getirir.
"""

import nibabel as nib
import numpy as np

from src.visualization.mesh_export import export_all_structures


def _load_mask(totalseg_output_dir: str, filename: str):
    img = nib.load(f"{totalseg_output_dir}/{filename}")
    mask = img.get_fdata().astype(np.uint8)
    spacing = img.header.get_zooms()[:3]
    return mask, tuple(spacing)


def export_vessel_meshes(totalseg_output_dir: str, mesh_output_dir: str, exclude_heart: bool = True):
    """Arter ve ven maskelerini mesh'e çevirir.

    exclude_heart=True: kalp bölgesini (TotalSegmentator'ın heart.nii.gz'i
    ile) damar maskelerinden çıkarır -- venlerin sol atriuma bağlandığı
    yerde kalbin kendisinin "ven" olarak görünmesini önler.
    """
    artery_mask, spacing = _load_mask(totalseg_output_dir, "lung_arteries.nii.gz")
    vein_mask, _ = _load_mask(totalseg_output_dir, "lung_veins.nii.gz")

    if exclude_heart:
        heart_mask, _ = _load_mask(totalseg_output_dir, "heart.nii.gz")
        if heart_mask.shape == artery_mask.shape:
            artery_mask = artery_mask & (~heart_mask.astype(bool))
            vein_mask = vein_mask & (~heart_mask.astype(bool))
        else:
            print(f"[UYARI] heart.nii.gz boyutu ({heart_mask.shape}) damar maskeleriyle "
                  f"({artery_mask.shape}) eşleşmiyor, kalp temizliği atlandı.")

    combined = np.zeros_like(artery_mask, dtype=np.uint8)
    combined[artery_mask == 1] = 1
    combined[vein_mask == 1] = 2

    structures_cfg = {
        "artery": {"label_value": 1, "color": [0.16, 0.38, 0.90], "opacity": 0.8},
        "vein":   {"label_value": 2, "color": [0.86, 0.11, 0.14], "opacity": 0.8},
    }

    export_all_structures(combined, spacing, structures_cfg, mesh_output_dir)
    return structures_cfg


"""
TotalSegmentator'ın ürettiği TÜM ilgili yapıları (loblar, hava yolları,
arter, ven) tek bir sahnede birleştirir. Hepsi aynı kaynaktan geldiği
için koordinat hizalama sorunu yoktur.
"""

import nibabel as nib
import numpy as np
from src.visualization.mesh_export import export_all_structures


def export_full_totalseg_scene(totalseg_output_dir: str, mesh_output_dir: str):
    files = {
        "lung_upper_lobe_left": "lung_upper_lobe_left.nii.gz",
        "lung_lower_lobe_left": "lung_lower_lobe_left.nii.gz",
        "lung_upper_lobe_right": "lung_upper_lobe_right.nii.gz",
        "lung_middle_lobe_right": "lung_middle_lobe_right.nii.gz",
        "lung_lower_lobe_right": "lung_lower_lobe_right.nii.gz",
        "airway": "lung_airways.nii.gz",
        "artery": "lung_arteries.nii.gz",
        "vein": "lung_veins.nii.gz",
    }

    colors = {
        "lung_upper_lobe_left": [0.85, 0.22, 0.18], "lung_lower_lobe_left": [0.62, 0.28, 0.82],
        "lung_upper_lobe_right": [0.26, 0.72, 0.36], "lung_middle_lobe_right": [0.88, 0.56, 0.14],
        "lung_lower_lobe_right": [0.22, 0.52, 0.82],
        "airway": [1.0, 1.0, 1.0], "artery": [0.16, 0.38, 0.90], "vein": [0.86, 0.11, 0.14],
    }
    opacities = {k: (0.25 if "lobe" in k else 0.8) for k in files}

    ref_img = nib.load(f"{totalseg_output_dir}/{files['airway']}")
    combined = np.zeros(ref_img.shape, dtype=np.uint8)
    spacing = ref_img.header.get_zooms()[:3]

    structures_cfg = {}
    for i, (name, fname) in enumerate(files.items(), start=1):
        mask = nib.load(f"{totalseg_output_dir}/{fname}").get_fdata().astype(bool)
        combined[mask] = i
        structures_cfg[name] = {"label_value": i, "color": colors[name], "opacity": opacities[name]}

    export_all_structures(combined, spacing, structures_cfg, mesh_output_dir)
    return structures_cfg