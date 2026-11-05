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

    if cfg.get("visualization", {}).get("bronkopulmoner_segmentler", True):
        try:
            structures_cfg.update(_segmentleri_ekle(
                totalseg_output_dir, mesh_output_dir, spacing, ref_shape
            ))
        except Exception as hata:
            # Segment çıkarımı sahnenin geri kalanını asla engellememeli:
            # loblar, damarlar ve tümör zaten üretilmiş durumda.
            print(f"[UYARI] Bronkopulmoner segmentler eklenemedi: {hata}")

    return structures_cfg, model


# Segment renkleri: her lob kendi ton ailesinden, lob renkleriyle uyumlu.
# Aynı lobun segmentleri birbirinden ayırt edilebilsin diye parlaklık kaydırılır.
SEGMENT_TON = {
    "lung_upper_lobe_right": [0.26, 0.72, 0.36],
    "lung_middle_lobe_right": [0.88, 0.56, 0.14],
    "lung_lower_lobe_right": [0.22, 0.52, 0.82],
    "lung_upper_lobe_left": [0.85, 0.22, 0.18],
    "lung_lower_lobe_left": [0.62, 0.28, 0.82],
}


def _segment_rengi(lob: str, sira: int, toplam: int):
    """Lobun ana tonunu, segment sırasına göre açıp koyultur."""
    taban = SEGMENT_TON.get(lob, [0.6, 0.6, 0.6])
    # -0.25 ile +0.25 arasında parlaklık kaydırması
    kaydir = (sira / max(1, toplam - 1) - 0.5) * 0.5 if toplam > 1 else 0.0
    return [float(min(1.0, max(0.05, k + kaydir))) for k in taban]


def _segmentleri_ekle(totalseg_output_dir: str, mesh_output_dir: str,
                      spacing: tuple, ref_shape) -> dict:
    """Bronkopulmoner segmentleri çıkarıp sahneye ayrı yapılar olarak ekler.

    Segmentler lobları tam olarak böldüğü için ayrı bir etiket haritasından
    üretilirler; aynı dizide `combined` üzerine yazsalardı lobları silerlerdi.
    """
    from src.analysis.segments import segmentleri_cikar

    segment_dir = os.path.join(totalseg_output_dir, "segmentler")
    sonuc = segmentleri_cikar(totalseg_output_dir, segment_dir)
    if not sonuc["segmentler"]:
        print("[UYARI] Bronkopulmoner segment üretilemedi.")
        return {}

    etiket_yolu = os.path.join(segment_dir, "segmentler_etiket.nii.gz")
    etiket = nib.load(etiket_yolu).get_fdata().astype(np.int16)
    if etiket.shape != ref_shape:
        print(f"[UYARI] Segment etiket boyutu uyuşmuyor "
              f"({etiket.shape} != {ref_shape}), segmentler atlanıyor.")
        return {}

    lob_icinde = {}
    for kayit in sonuc["segmentler"]:
        lob_icinde.setdefault(kayit["lob"], []).append(kayit)

    segment_cfg = {}
    for lob, kayitlar in lob_icinde.items():
        taraf = "sol" if lob.endswith("_left") else "sag"
        for sira, kayit in enumerate(kayitlar):
            ad = f"segment_{taraf}_{kayit['etiket'].replace('+', '_')}"
            segment_cfg[ad] = {
                "label_value": kayit["kod"],
                "color": _segment_rengi(lob, sira, len(kayitlar)),
                # Segmentler loblarla aynı hacmi kapladığından varsayılan olarak
                # loblardan daha saydam; kullanıcı panelden tek tek açabilir.
                "opacity": 0.18,
            }

    # Segmentler ikincil yapı: seyreltilerek üretilir. 0,85 ölçümle seçildi --
    # tek segmentte 90.152 üçgen 13.522'ye iniyor (STL 60 MB -> ~9 MB) ve
    # yarı saydam arka plan yüzeyinde fark görünmüyor. Sahne GLB'si zaten
    # 73 MB; seyreltmeden eklemek görüntüleyiciyi gereksiz yere yorardı.
    export_all_structures(etiket, spacing, segment_cfg, mesh_output_dir, decimate=0.85)
    print(f"  {len(segment_cfg)} bronkopulmoner segment sahneye eklendi.")
    return segment_cfg