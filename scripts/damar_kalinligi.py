"""Damar kalinligini MERKEZ HATTI boyunca olcer ve anatomiyle karsilastirir.

NEDEN BU OLCUM
--------------
Ilk olcumde maske icindeki mesafe donusumunun medyanina bakmistim ve
"yaricap medyani 1,46 mm, makul" demistim. BU OLCUM YANILTICI: mesafe
donusumu damarin ICINDEKI her voksel icin hesaplanir ve kalin damarlar cok
daha fazla voksel icerdigi icin dagilimi kendilerine ceker. Ayrica bir
silindirin icindeki EDT degerleri 0 ile R arasinda dagilir, medyani R degil
~0,4R'dir -- yani gercek yaricap gorunenden buyuktur.

Dogrusu: damari ISKELETLE, EDT'yi yalnizca MERKEZ HATTI vokselerinde ornekle.
Merkez hattindaki EDT degeri o noktadaki GERCEK yaricaptir ve her dal
kalinligina esit agirlik verir.

ANATOMIK BEKLENTI (capa gore)
-----------------------------
    ana pulmoner arter      ~25-30 mm
    lober arter             ~10-15 mm
    segmental arter         ~5-8 mm
    subsegmental            ~2-5 mm
    daha kucuk              <2 mm

Akciger ICINDEKI damar hacminin buyuk kismi segmental ve altindaki
dallarda olmali; merkez hatti capi medyani 10 mm civarinda cikiyorsa maske
sismis demektir.

Kullanim:
    python scripts/damar_kalinligi.py outputs/totalseg_temp
"""
import os
import sys

import nibabel as nib
import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

seg_dir = sys.argv[1]
LOBLAR = ["lung_upper_lobe_left", "lung_lower_lobe_left", "lung_upper_lobe_right",
          "lung_middle_lobe_right", "lung_lower_lobe_right"]


def yukle(ad):
    yol = os.path.join(seg_dir, ad + ".nii.gz")
    if not os.path.isfile(yol):
        return None, None
    n = nib.load(yol)
    return np.asarray(n.dataobj) > 0.5, n


akciger = None
for lob in LOBLAR:
    m, _ = yukle(lob)
    if m is not None:
        akciger = m if akciger is None else (akciger | m)

print(f"{'yapi':12s} {'merkez hatti capi (mm)':>42s}")
print(f"{'':12s} {'medyan':>8s} {'%25':>7s} {'%75':>7s} {'%95':>7s} {'maks':>7s}")
print("-" * 56)

for ad, dosya in [("Arter", "lung_arteries"), ("Ven", "lung_veins"),
                  ("Hava yolu", "lung_airways")]:
    m, n = yukle(dosya)
    if m is None:
        continue
    zoom = n.header.get_zooms()[:3]

    # Olcum AKCIGER ICINDE: hiler/mediastinal ana damarlar dogal olarak kalin,
    # onlari da sayarsak "sismis mi" sorusunu bulandirirlar.
    if akciger is not None:
        m = m & akciger

    edt = ndimage.distance_transform_edt(m, sampling=zoom)
    # skeletonize izotropik varsayar; z ekseni farkli oldugu icin yalnizca
    # merkez hattini BULMAK amaciyla kullanilir, olcum EDT'den gelir.
    iskelet = skeletonize(m)
    cap = 2.0 * edt[iskelet]
    cap = cap[cap > 0]
    if cap.size == 0:
        continue
    print(f"{ad:12s} {np.median(cap):8.1f} {np.percentile(cap,25):7.1f} "
          f"{np.percentile(cap,75):7.1f} {np.percentile(cap,95):7.1f} {cap.max():7.1f}")

print()
print("Karsilastirma -- anatomik cap araliklari:")
print("   segmental arter 5-8 mm | subsegmental 2-5 mm | daha kucuk <2 mm")
print("   Akciger icindeki dallarin cogu 2-6 mm bandinda olmali.")
