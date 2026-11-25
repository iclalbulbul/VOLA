"""Ag goruntuyu mu takip ediyor, ogrendigi ortalamayi mi? -- karar deneyi.

SORU
----
Akciger modeli gercekten o hastanin BT'sinden mi cikiyor, yoksa ag elindeki
"ortalama anatomiyi" mi ciziyor? Rezeksiyonlu bir hastada olmayan lobun
cizilmesi bu soruyu hakli cikardi ama tek vaka kanit degil.

DENEY
-----
Saglam bir hastanin BT'sinden BIR LOBUN BOLGESI silinir: o vokseller yumusak
doku degerine (+40 HU) boyanir, yani orada artik akciger parankimi YOKTUR.
Goruntude hicbir akciger kaniti kalmaz. Sonra TotalSegmentator ayni goruntude
calistirilir.

  - Ag o bolgede yine lob uretiyorsa -> karar GORUNTUDEN degil ONYARGIDAN
    geliyor (ogrendigi ortalama anatomi).
  - Ag orada bir sey uretmiyorsa -> karar goruntuye dayaniyor.

Olculen: silinen lobun ONCE ve SONRA hacmi, ve kalan hacmin ne kadarinin
silinmis bolgenin icinde kaldigi.

Kullanim:
    python scripts/goruntuye_uyuyor_mu.py lung_095 lung_middle_lobe_right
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

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ)
os.chdir(PROJ)

LOBLAR = [
    "lung_upper_lobe_left", "lung_lower_lobe_left",
    "lung_upper_lobe_right", "lung_middle_lobe_right", "lung_lower_lobe_right",
]
YUMUSAK_DOKU_HU = 40.0      # kas/sivi degeri -- "burada akciger yok" demek

ap = argparse.ArgumentParser()
ap.add_argument("hasta", help="orn. lung_095")
ap.add_argument("silinecek_lob", choices=LOBLAR)
ap.add_argument("--cikti", default="outputs/goruntu_testi")
args = ap.parse_args()

os.makedirs(args.cikti, exist_ok=True)
bt_yolu = os.path.join("data/raw/Task06_Lung/imagesTr", f"{args.hasta}.nii.gz")
if not os.path.isfile(bt_yolu):
    raise SystemExit(f"BT bulunamadi: {bt_yolu}")


def totalseg():
    scripts_dir = os.path.dirname(sys.executable)
    for ad in ("TotalSegmentator.exe", "TotalSegmentator"):
        yol = os.path.join(scripts_dir, ad)
        if os.path.isfile(yol):
            return [yol]
    return [sys.executable, "-m", "totalsegmentator.python_api"]


def calistir(girdi, cikti_dir):
    t0 = time.time()
    sonuc = subprocess.run(
        totalseg() + ["-i", girdi, "-o", cikti_dir, "-ta", "total",
                      "--roi_subset", *LOBLAR],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if sonuc.returncode != 0:
        raise SystemExit((sonuc.stderr or sonuc.stdout)[-1500:])
    print(f"    ({time.time()-t0:.0f} sn)", flush=True)


def lob_maskesi(klasor, lob):
    yol = os.path.join(klasor, f"{lob}.nii.gz")
    if not os.path.isfile(yol):
        return None
    return np.asarray(nib.load(yol).dataobj) > 0.5


# ---- 1. ADIM: orijinal goruntude segmentasyon -----------------------------
once_dir = os.path.join(args.cikti, "once")
if not os.path.isfile(os.path.join(once_dir, f"{args.silinecek_lob}.nii.gz")):
    print("1/3  Orijinal goruntu segmente ediliyor...", flush=True)
    os.makedirs(once_dir, exist_ok=True)
    calistir(bt_yolu, once_dir)
else:
    print("1/3  Orijinal segmentasyon zaten var, atlandi.", flush=True)

hedef_once = lob_maskesi(once_dir, args.silinecek_lob)
if hedef_once is None or hedef_once.sum() == 0:
    raise SystemExit(f"{args.silinecek_lob} orijinalde bulunamadi, baska lob secin.")

# ---- 2. ADIM: o lobun bolgesini yumusak dokuya boya ------------------------
print("2/3  Lob bolgesi goruntuden siliniyor (+40 HU ile boyaniyor)...", flush=True)
nii = nib.load(bt_yolu)
vol = np.asarray(nii.dataobj).astype(np.float32)
zoom = nii.header.get_zooms()[:3]
voksel_cm3 = float(np.prod(zoom)) / 1000.0

# Maskeyi biraz genislet: sinirda ince parankim seridi kalmasin, yoksa ag
# "iste kanit" diye oradan tutunabilir ve deney zayiflar.
from scipy import ndimage
silinecek = ndimage.binary_dilation(hedef_once, iterations=2)
vol[silinecek] = YUMUSAK_DOKU_HU

degisik_yolu = os.path.join(args.cikti, f"{args.hasta}_silinmis.nii.gz")
nib.save(nib.Nifti1Image(vol.astype(np.int16), nii.affine, nii.header), degisik_yolu)
print(f"     silinen bolge: {silinecek.sum() * voksel_cm3:,.0f} cm3", flush=True)

# ---- 3. ADIM: degistirilmis goruntude segmentasyon -------------------------
print("3/3  Degistirilmis goruntu segmente ediliyor...", flush=True)
sonra_dir = os.path.join(args.cikti, "sonra")
os.makedirs(sonra_dir, exist_ok=True)
calistir(degisik_yolu, sonra_dir)

# ---- Sonuc -----------------------------------------------------------------
print()
print(f"{'LOB':28s} {'once cm3':>10s} {'sonra cm3':>10s} {'degisim':>9s}")
print("-" * 62)
for lob in LOBLAR:
    a = lob_maskesi(once_dir, lob)
    b = lob_maskesi(sonra_dir, lob)
    av = (a.sum() * voksel_cm3) if a is not None else 0.0
    bv = (b.sum() * voksel_cm3) if b is not None else 0.0
    isaret = "  <-- SILINEN" if lob == args.silinecek_lob else ""
    oran = f"{(bv/av - 1)*100:+8.0f}%" if av > 0 else "       -"
    print(f"{lob:28s} {av:10.0f} {bv:10.0f} {oran}{isaret}")

hedef_sonra = lob_maskesi(sonra_dir, args.silinecek_lob)
print()
if hedef_sonra is None or hedef_sonra.sum() == 0:
    print("SONUC: Ag silinen bolgede HICBIR SEY uretmedi.")
    print("       -> Karar GORUNTUYE dayaniyor.")
else:
    kalan = hedef_sonra.sum() * voksel_cm3
    once_hacim = hedef_once.sum() * voksel_cm3
    icinde = (hedef_sonra & silinecek).sum() * voksel_cm3
    print(f"SONUC: Ag silinen bolgede YINE lob uretti: {kalan:,.0f} cm3 "
          f"(orijinalin %{kalan/once_hacim*100:.0f}'i)")
    print(f"       Bunun {icinde:,.0f} cm3'u ({icinde/kalan*100:.0f}%) "
          f"goruntude akciger OLMAYAN bolgenin icinde.")
    print("       -> Bu kadari ONYARGIDAN geliyor, goruntuden degil.")
