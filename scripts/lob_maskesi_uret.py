"""Dogrulama hastalari icin TotalSegmentator lob maskelerini uretir.

NEDEN
-----
Yanlis pozitif odak sayisini DOGRU olcebilmek icin, cikarim hattinin
kullandigi akciger filtresinin aynisi gerekiyor. Kaba HU maskesi
(get_lung_context_mask) bu is icin KULLANILAMAZ: tumor yumusak doku
oldugu icin HU < -500 esiginin disinda kalir ve maske tumoru siler.
Olculdu: HU maskesiyle tespit orani %75 -> %25, hacim medyan orani
0,890 -> 0,117. Gercek hat (combine_full_scene) zaten TotalSegmentator
lob maskelerini kullaniyor; burada da o uretilir.

Cikti: her hasta icin <cikti>/<hasta>_lob.nii.gz -- bes lobun birlesimi,
orijinal goruntunun affine'i ile. Olcum betigi bunu ayni val transform
zincirinden gecirerek metrik uzayina hizalar.

Kullanim:
    python scripts/lob_maskesi_uret.py outputs/val_loblar
    python scripts/lob_maskesi_uret.py outputs/val_loblar --limit 1
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time

import nibabel as nib
import numpy as np
import yaml

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ)
os.chdir(PROJ)

from sklearn.model_selection import train_test_split
from src.data.dataset import build_data_dicts

LOBLAR = [
    "lung_upper_lobe_left", "lung_lower_lobe_left",
    "lung_upper_lobe_right", "lung_middle_lobe_right", "lung_lower_lobe_right",
]

ap = argparse.ArgumentParser()
ap.add_argument("cikti")
ap.add_argument("--limit", type=int, default=0, help="yalnizca ilk N hasta")
args = ap.parse_args()

os.makedirs(args.cikti, exist_ok=True)

cfg = yaml.safe_load(open("configs/config.yaml", encoding="utf-8"))
data = build_data_dicts(cfg["paths"]["images_dir"], cfg["paths"]["labels_dir"])
_, val_files = train_test_split(data, test_size=0.2, random_state=42)
if args.limit:
    val_files = val_files[: args.limit]
print(f"hasta: {len(val_files)}", flush=True)


def totalseg_komutu():
    """app.py ile ayni mantik: venv'in Scripts klasorundeki calistirilabilir."""
    scripts_dir = os.path.dirname(sys.executable)
    for ad in ("TotalSegmentator.exe", "TotalSegmentator"):
        yol = os.path.join(scripts_dir, ad)
        if os.path.isfile(yol):
            return [yol]
    return [sys.executable, "-m", "totalsegmentator.python_api"]


komut = totalseg_komutu()
print(f"komut: {komut}", flush=True)

basla = time.time()
for i, kayit in enumerate(val_files, start=1):
    img_yolu = kayit["image"]
    ad = os.path.basename(img_yolu).replace(".nii.gz", "")
    hedef = os.path.join(args.cikti, f"{ad}_lob.nii.gz")
    if os.path.isfile(hedef):
        print(f"  [{i}/{len(val_files)}] {ad} zaten var, atlandi", flush=True)
        continue

    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        # --roi_subset yalnizca gereken yapilari yazar; tum 'total' gorevine
        # gore belirgin olcude hizli.
        sonuc = subprocess.run(
            komut + ["-i", img_yolu, "-o", tmp, "-ta", "total",
                     "--roi_subset", *LOBLAR],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        if sonuc.returncode != 0:
            detay = (sonuc.stderr or sonuc.stdout or "").strip()
            print(f"  [{i}/{len(val_files)}] {ad} BASARISIZ\n{detay[-800:]}", flush=True)
            continue

        birlesim, ref = None, None
        eksik = []
        for lob in LOBLAR:
            yol = os.path.join(tmp, f"{lob}.nii.gz")
            if not os.path.isfile(yol):
                eksik.append(lob)
                continue
            nii = nib.load(yol)
            m = np.asarray(nii.dataobj).astype(bool)
            birlesim = m if birlesim is None else (birlesim | m)
            ref = nii
        if birlesim is None:
            print(f"  [{i}/{len(val_files)}] {ad} lob bulunamadi", flush=True)
            continue
        if eksik:
            print(f"      uyari: eksik lob {eksik}", flush=True)

        nib.save(nib.Nifti1Image(birlesim.astype(np.uint8), ref.affine, ref.header),
                 hedef)

    print(f"  [{i}/{len(val_files)}] {ad} bitti  {time.time()-t0:.0f} sn "
          f"(toplam {time.time()-basla:.0f} sn)", flush=True)

print(f"\ntoplam sure: {time.time()-basla:.0f} sn")
