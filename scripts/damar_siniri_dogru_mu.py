"""Damar maskesinin SINIRI goruntuye oturuyor mu? -- HU profili testi.

SORU
----
Gogus cerrahisi danismanimiz damarlarin anatomik olarak bu kadar kalin
olmadigini soyledi. Merkez hatti olcumu capi 3,0 mm (subsegmental aralik)
buldu, yani maske SAYISAL olarak sismis gorunmuyor. Peki sinir goruntunun
neresine oturuyor?

YONTEM
------
Kontrastli BT'de damar lumeni PARLAK (HU 150+), akciger parankimi KOYU
(-700..-900). Maskenin sinirindan iceri ve disari dogru ortalama HU profili
cikarilir:

  - Maske DOGRUYSA: sinirin hemen icinde yuksek HU, disinda ani dusus.
  - Maske SISMISSE: sinirin icinde zaten parankim degeri gorunur, yani
    maske gercek damarin disina tasmistir.

Her mesafe kabugu icin medyan HU raporlanir. "Damar sayilacak" esik olarak
-100 HU alinir (parankim ile lumen arasinda genis bir bosluk var, esigin
tam yeri sonucu degistirmiyor).

Kullanim:
    python scripts/damar_siniri_dogru_mu.py outputs/totalseg_temp <BT.nii.gz>
"""
import os
import sys

import nibabel as nib
import numpy as np
from scipy import ndimage

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

seg_dir, ct_yolu = sys.argv[1], sys.argv[2]
LOBLAR = ["lung_upper_lobe_left", "lung_lower_lobe_left", "lung_upper_lobe_right",
          "lung_middle_lobe_right", "lung_lower_lobe_right"]
DAMAR_ESIGI = -100.0      # bunun ustu "damar/yumusak doku", alti parankim


def yukle(ad):
    yol = os.path.join(seg_dir, ad + ".nii.gz")
    if not os.path.isfile(yol):
        return None, None
    n = nib.load(yol)
    return np.asarray(n.dataobj) > 0.5, n


ct = np.asarray(nib.load(ct_yolu).dataobj).astype(np.float32)

akciger = None
for lob in LOBLAR:
    m, _ = yukle(lob)
    if m is not None:
        akciger = m if akciger is None else (akciger | m)

for ad, dosya in [("ARTER", "lung_arteries"), ("VEN", "lung_veins")]:
    m, n = yukle(dosya)
    if m is None:
        continue
    zoom = n.header.get_zooms()[:3]
    if m.shape != ct.shape:
        print(f"{ad}: BT ile boyut uyusmuyor, atlandi")
        continue
    if akciger is not None:
        m = m & akciger           # hiler ana damarlar disarida

    ic = ndimage.distance_transform_edt(m, sampling=zoom)     # maske icinde
    dis = ndimage.distance_transform_edt(~m, sampling=zoom)   # maske disinda
    # Isaretli mesafe: + iceri, - disari
    isaretli = np.where(m, ic, -dis)

    print(f"\n{ad}  (akciger icinde, {int(m.sum()):,} voksel)")
    print(f"{'sinira gore':>14s} {'medyan HU':>10s} {'damar sayilan %':>16s}")
    print("-" * 44)
    kabuklar = [(3.0, 99.0, "+3 mm ve ici"), (2.0, 3.0, "+2..3 mm"),
                (1.0, 2.0, "+1..2 mm"), (0.0, 1.0, "0..+1 mm (sinir ici)"),
                (-1.0, 0.0, "-1..0 mm (sinir disi)"), (-2.0, -1.0, "-2..-1 mm"),
                (-3.0, -2.0, "-3..-2 mm")]
    for alt, ust, etiket in kabuklar:
        sec = (isaretli > alt) & (isaretli <= ust)
        if akciger is not None:
            sec = sec & akciger
        if sec.sum() < 200:
            continue
        deger = ct[sec]
        print(f"{etiket:>22s} {np.median(deger):10.0f} "
              f"{(deger > DAMAR_ESIGI).mean()*100:15.1f}%")

print()
print("Yorum: 'sinir ici' kabugunda damar sayilan oran DUSUKSE maske gercek")
print("       damarin disina tasmis demektir (her tasma ~1 voksel = ~0,85 mm")
print("       capa ~1,7 mm ekler).")
