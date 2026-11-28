"""Etiket-goruntu hizalamasini tum veri setinde denetler.

NEDEN
-----
Gogus cerrahisi danismanimiz lung_096'da maskenin z ekseninde ters
durdugunu buldu. Dogrulandi:

    dosyadaki maske : ic HU -896, cevre -899  (fark +4)    <- SAF HAVA
    z ters cevrilmis: ic HU -333, cevre -845  (fark +512)

Goruntu ve etiketin affine'leri BIREBIR AYNI (ikisi de LAS), yani bu bir
baslik/yonelim uyusmazligi DEGIL -- verinin kendisi bozuk. Bunun onemli bir
sonucu var: Orientationd eklemek bu sorunu COZMEZ, ikisini de ayni sekilde
dondurur ve uyusmazlik aynen kalir.

YONTEM
------
Iki olcut birlikte kullanilir:

1. MUTLAK OLCUT -- maskenin ici hava mi?
   Tumor yumusak dokudur (yaklasik -100...+100 HU). Maske icinin medyani
   -500 HU'nun altindaysa o etiket FIZIKSEL OLARAK IMKANSIZDIR; neyle
   karsilastirildigindan bagimsiz olarak yanlistir. En guvenilir olcut budur.

2. GORECELI OLCUT -- cevirme iyilestiriyor mu?
   Maske 8 olasi eksen cevirmesiyle denenir; ici-cevresi HU farki belirgin
   artiyorsa vaka supheli sayilir. Bu olcut tek basina yanilabilir: cevrilen
   maske mediastene veya kalbe denk gelirse fark sahte sekilde buyur. Bu
   yuzden 1. olcut olmadan karar verilmez.

Hiz: islemler maskenin sinirlayici kutusu + pay icinde yapilir. Tam hacimde
calismak vaka basina ~30 sn surerken bu sekilde saniyenin altina iniyor.

Kullanim:
    python scripts/etiket_hizalama_denetimi.py
    python scripts/etiket_hizalama_denetimi.py <imagesTr> <labelsTr>
"""
import csv
import glob
import itertools
import os
import sys

import nibabel as nib
import numpy as np
from scipy import ndimage

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(PROJ)
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

IMG_DIR = sys.argv[1] if len(sys.argv) > 2 else "data/raw/Task06_Lung/imagesTr"
LBL_DIR = sys.argv[2] if len(sys.argv) > 2 else "data/raw/Task06_Lung/labelsTr"

HAVA_ESIGI = -500.0      # bunun altindaki "tumor" fiziksel olarak imkansiz
IYILESME_ESIGI = 150.0   # cevirme bu kadar iyilestiriyorsa supheli
PAY = 12                 # sinirlayici kutuya eklenen voksel payi


def kutu(m, sekil):
    yer = np.argwhere(m)
    alt = np.maximum(yer.min(axis=0) - PAY, 0)
    ust = np.minimum(yer.max(axis=0) + PAY + 1, sekil)
    return tuple(slice(a, b) for a, b in zip(alt, ust))


def fark(img, m):
    """Maske ici ile 3 voksellik cevre halkasi arasindaki medyan HU farki."""
    if not m.any():
        return None, None
    k = kutu(m, m.shape)
    ic_k, img_k = m[k], img[k]
    halka = ndimage.binary_dilation(ic_k, iterations=3) & ~ic_k
    if not halka.any():
        return None, None
    ic = float(np.median(img_k[ic_k]))
    return ic, ic - float(np.median(img_k[halka]))


satirlar = []
for img_yolu in sorted(glob.glob(os.path.join(IMG_DIR, "*.nii*"))):
    ad = os.path.basename(img_yolu)
    lbl_yolu = os.path.join(LBL_DIR, ad)
    if not os.path.exists(lbl_yolu):
        print(f"{ad}: etiket yok")
        continue

    i_nii, l_nii = nib.load(img_yolu), nib.load(lbl_yolu)
    if i_nii.shape[:3] != l_nii.shape[:3]:
        print(f"{ad}: boyut farkli")
        satirlar.append([ad, "boyut farkli", "", "", "", ""])
        continue

    img = np.asanyarray(i_nii.dataobj).astype(np.float32)
    maske = np.asanyarray(l_nii.dataobj) > 0
    if not maske.any():
        satirlar.append([ad, "maske bos", "", "", "", ""])
        continue

    affine_ayni = bool(np.allclose(i_nii.affine, l_nii.affine))

    skorlar, icler = {}, {}
    for cevir in itertools.product([0, 1], repeat=3):
        m = maske
        for eksen in range(3):
            if cevir[eksen]:
                m = np.flip(m, eksen)
        ic, f = fark(img, m)
        if f is not None:
            skorlar[cevir], icler[cevir] = f, ic

    orij_ic, orij_fark = icler[(0, 0, 0)], skorlar[(0, 0, 0)]
    en_iyi = max(skorlar, key=skorlar.get)
    eksen = "".join("xyz"[i] for i in range(3) if en_iyi[i]) or "-"

    havada = orij_ic < HAVA_ESIGI
    iyilesme = skorlar[en_iyi] - orij_fark
    if havada and en_iyi != (0, 0, 0) and iyilesme > IYILESME_ESIGI:
        durum = "BOZUK"
    elif havada:
        durum = "etiket havada"
    elif en_iyi != (0, 0, 0) and iyilesme > IYILESME_ESIGI:
        durum = "supheli"
    else:
        durum = "tamam"

    satirlar.append([ad, durum, f"{orij_ic:.0f}", f"{orij_fark:.0f}",
                     eksen, f"{skorlar[en_iyi]:.0f}"])
    isaret = "  <==" if durum in ("BOZUK", "etiket havada") else ""
    print(f"{ad:18s} {durum:14s} ic {orij_ic:+7.0f} HU  fark {orij_fark:+6.0f}"
          f"  -> {eksen} cevrilince {skorlar[en_iyi]:+6.0f}"
          f"{'' if affine_ayni else '  [AFFINE FARKLI]'}{isaret}", flush=True)

with open("outputs/etiket_hizalama.csv", "w", newline="", encoding="utf-8") as f:
    y = csv.writer(f)
    y.writerow(["vaka", "durum", "ic_HU", "fark_dosyadaki", "en_iyi_cevirme", "fark_en_iyi"])
    y.writerows(satirlar)

print()
for d in ("BOZUK", "etiket havada", "supheli", "tamam", "maske bos", "boyut farkli"):
    n = sum(1 for s in satirlar if s[1] == d)
    if n:
        print(f"  {d:14s} {n:3d} vaka")
print(f"\ntoplam {len(satirlar)} vaka -> outputs/etiket_hizalama.csv")
