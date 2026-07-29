"""
Otonom tümör tahminini (orijinal BT çözünürlüğüne geri hizalanmış hâliyle)
TotalSegmentator'ın ürettiği lob/hava yolu/damar yapılarıyla TEK bir
sahnede, doğru koordinatlarla birleştirir.
"""

import os
import nibabel as nib
import numpy as np

from src.inference.predict_and_visualize import predict_full_resolution
from src.visualization.mesh_export import export_all_structures


def build_combined_scene(cfg, image_path, totalseg_output_dir, mesh_output_dir, device, model=None):
    tumor_mask, spacing, model = predict_full_resolution(cfg, image_path, device, model)

    totalseg_files = {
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
        "tumor": [1.0, 0.0, 0.0],
    }
    opacities = {k: (0.2 if "lobe" in k else 0.7) for k in colors}
    opacities["tumor"] = 1.0

    combined, ref_shape, structures_cfg = None, None, {}

    for i, (name, fname) in enumerate(totalseg_files.items(), start=1):
        mask = nib.load(os.path.join(totalseg_output_dir, fname)).get_fdata().astype(bool)
        if combined is None:
            combined = np.zeros(mask.shape, dtype=np.uint8)
            ref_shape = mask.shape
        if mask.shape != ref_shape:
            print(f"[UYARI] {name} boyutu uyuşmuyor ({mask.shape} != {ref_shape}), atlanıyor.")
            continue
        combined[mask] = i
        structures_cfg[name] = {"label_value": i, "color": colors[name], "opacity": opacities[name]}

    tumor_label = len(totalseg_files) + 1
    print(f"Tümör maskesi boyutu: {tumor_mask.shape}, referans boyut: {ref_shape}")
    if tumor_mask.shape == ref_shape:
        combined[tumor_mask == 1] = tumor_label
        structures_cfg["tumor"] = {"label_value": tumor_label, "color": colors["tumor"], "opacity": opacities["tumor"]}
        print("Tümör başarıyla sahneye hizalandı.")
    else:
        print("[UYARI] Boyut uyuşmazlığı -- tümör sahneye eklenemedi. Bu durumu birlikte inceleyelim.")

    export_all_structures(combined, spacing, structures_cfg, mesh_output_dir)
    return structures_cfg, model