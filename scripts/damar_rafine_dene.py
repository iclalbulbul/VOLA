"""Damar maskesini goruntuye oturtmayi dener ve kazanci olcer.

NEDEN
-----
HU profili testi (scripts/damar_siniri_dogru_mu.py) maskenin en distaki
1-2 mm'lik kabugunun damar DEGIL parankim oldugunu gosterdi:

    sinir ici 0..+1 mm : medyan HU -526, damar sayilan %6,8
    +1..2 mm           : medyan HU -148, damar sayilan %42,9
    +2..3 mm ve icerisi: medyan HU   72, damar sayilan %95,9

Yani maske gercek damarin disina tasiyor. Bu, gogus cerrahisi danismanimizin
"damarlar anatomik olarak bu kadar kalin degil" gozlemini dogruluyor.

YONTEM
------
Maske ICINDE kalip HU esiginin ALTINDA olan vokseller atilir. Veriyi
bozmuyoruz; segmentasyonun kullanmadigi goruntu kanitini uyguluyoruz.
Kontrastli calismada lumen ~+100 HU, kontrastsizda ~+40; parankim -780.
Arada genis bir bosluk var, esigin tam yeri kritik degil.

Rafine sonrasi kucuk delikler kapatilir ve bagli olmayan kirinti bilesenler
atilir -- yoksa agac paramparca olur.

OLCULENLER (once/sonra)
-----------------------
  hacim, merkez hatti capi, baglantililik, ve rafine maskenin HU profili

Kullanim:
    python scripts/damar_rafine_dene.py outputs/totalseg_temp <BT.nii.gz> [esik]
"""
import os
import sys

import nibabel as nib
import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

seg_dir, ct_yolu = sys.argv[1], sys.argv[2]
ESIK = float(sys.argv[3]) if len(sys.argv) > 3 else -300.0
MIN_BILESEN_VOKSEL = 50

LOBLAR = ["lung_upper_lobe_left", "lung_lower_lobe_left", "lung_upper_lobe_right",
          "lung_middle_lobe_right", "lung_lower_lobe_right"]


def yukle(ad):
    yol = os.path.join(seg_dir, ad + ".nii.gz")
    if not os.path.isfile(yol):
        return None, None
    n = nib.load(yol)
    return np.asarray(n.dataobj) > 0.5, n


def ozet(m, zoom, ct, baslik):
    hacim = m.sum() * float(np.prod(zoom)) / 1000.0
    edt = ndimage.distance_transform_edt(m, sampling=zoom)
    isk = skeletonize(m)
    cap = 2.0 * edt[isk]
    cap = cap[cap > 0]
    etiket, n = ndimage.label(m)
    if n:
        boylar = ndimage.sum(m, etiket, range(1, n + 1))
        en_buyuk = boylar.max() / boylar.sum() * 100
    else:
        en_buyuk = 0.0
    damar_orani = (ct[m] > -100).mean() * 100 if m.any() else 0.0
    print(f"  {baslik:10s} hacim {hacim:6.0f} cm3 | cap medyan {np.median(cap):4.1f} mm "
          f"| %95 {np.percentile(cap, 95):4.1f} mm | parca {n:4d} "
          f"(en buyuk %{en_buyuk:.1f}) | damar yogunlugunda %{damar_orani:.0f}")


ct = np.asarray(nib.load(ct_yolu).dataobj).astype(np.float32)
akciger = None
for lob in LOBLAR:
    m, _ = yukle(lob)
    if m is not None:
        akciger = m if akciger is None else (akciger | m)

print(f"HU esigi: {ESIK:.0f}\n")

for ad, dosya in [("ARTER", "lung_arteries"), ("VEN", "lung_veins")]:
    m, n = yukle(dosya)
    if m is None or m.shape != ct.shape:
        continue
    zoom = n.header.get_zooms()[:3]
    if akciger is not None:
        m = m & akciger

    print(ad)
    ozet(m, zoom, ct, "once")

    # 1) Goruntu kanitini uygula
    rafine = m & (ct > ESIK)
    # 2) Kucuk delikleri kapat: esik, lumen icindeki tek tuk dusuk vokselleri
    #    de atabiliyor; kapanis damari delik desik birakmayi onler.
    rafine = ndimage.binary_closing(rafine, iterations=1)
    rafine &= m          # kapanis maskenin disina tasmasin
    # 3) Kirinti bilesenleri at
    etiket, nb = ndimage.label(rafine)
    if nb:
        boylar = ndimage.sum(rafine, etiket, range(1, nb + 1))
        tut = [i + 1 for i, b in enumerate(boylar) if b >= MIN_BILESEN_VOKSEL]
        rafine = np.isin(etiket, tut)

    ozet(rafine, zoom, ct, "sonra")

    # Rafine maskenin sinir profili: tasma kalmis mi?
    ic = ndimage.distance_transform_edt(rafine, sampling=zoom)
    sinir = rafine & (ic <= 1.0)
    if sinir.sum() > 200:
        print(f"  {'':10s} rafine sinir (0..1 mm): medyan HU "
              f"{np.median(ct[sinir]):.0f}, damar sayilan "
              f"%{(ct[sinir] > -100).mean()*100:.0f}")
    print()
