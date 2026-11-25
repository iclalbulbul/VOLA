"""Damar segmentasyonunun ANATOMIK TUTARLILIGINI olcer.

NEDEN BU TESTLER
----------------
Arter ve ven maskelerinin DOGRULUGUNU olcemiyoruz: elimizde damar etiketli
referans veri yok. Ama anatominin kendisinden gelen, referans gerektirmeyen
tutarlilik kosullari var. Bir sartı saglamamak kesin hatadir; saglamak
dogrulugu kanitlamaz ama guven verir.

OLCULENLER
----------
1. BAGLANTILILIK -- gercek bir pulmoner arter agaci akciger basina TEK
   parcadir (hepsi pulmoner trunkusa baglidir). Maskenin yuzlerce ayri
   parcaya bolunmesi segmentasyon hatasidir. Hacmin ne kadarinin en buyuk
   bilesende toplandigi raporlanir.

2. ARTER-VEN TEMASI -- iki maske genis yuzeylerde birbirine yapisiyorsa ag
   tek bir damari ortadan ikiye bolmus olabilir. Komsu voksel sayisi
   uzerinden olculur.

3. PERIFERIK ERISIM -- agac plevraya ne kadar yaklasiyor? Cok erken
   kesiliyorsa model damarin buyuk kismini kaciriyordur. Akciger maskesinin
   icinde, damara en uzak noktanin mesafesi ile olculur.

4. KONTRAST -- kontrastsiz BT'de arter ve ven AYNI yogunluktadir; ag onlari
   yogunluktan degil topolojiden ayirmak zorunda kalir, bu da ayrimi
   kirilganlastirir. Aortadaki ortalama HU kontrast verilip verilmedigini
   soyler (kontrastsiz ~40 HU, kontrastli > 150 HU).

Kullanim:
    python scripts/damar_tutarlilik.py outputs/totalseg_temp <BT.nii.gz>
"""
import os
import sys

import nibabel as nib
import numpy as np
from scipy import ndimage

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

seg_dir = sys.argv[1]
ct_yolu = sys.argv[2] if len(sys.argv) > 2 else None

LOBLAR = ["lung_upper_lobe_left", "lung_lower_lobe_left", "lung_upper_lobe_right",
          "lung_middle_lobe_right", "lung_lower_lobe_right"]


def yukle(ad):
    yol = os.path.join(seg_dir, ad + ".nii.gz")
    if not os.path.isfile(yol):
        return None, None
    n = nib.load(yol)
    return np.asarray(n.dataobj) > 0.5, n


arter, n_art = yukle("lung_arteries")
ven, _ = yukle("lung_veins")
hava, _ = yukle("lung_airways")
if arter is None or ven is None:
    raise SystemExit(f"Damar maskesi bulunamadi: {seg_dir}")

zoom = n_art.header.get_zooms()[:3]
voksel_cm3 = float(np.prod(zoom)) / 1000.0
print(f"voksel: {tuple(round(float(z), 3) for z in zoom)} mm\n")

# --- 1. Baglantililik -------------------------------------------------------
print("1) BAGLANTILILIK  (gercek agac akciger basina tek parca olmali)")
print(f"   {'yapi':10s} {'hacim cm3':>10s} {'parca':>7s} {'en buyuk parca':>15s}")
for ad, m in [("Arter", arter), ("Ven", ven), ("Hava yolu", hava)]:
    if m is None:
        continue
    etiket, n = ndimage.label(m)
    if n == 0:
        print(f"   {ad:10s} {'bos':>10s}")
        continue
    boylar = ndimage.sum(m, etiket, range(1, n + 1))
    en_buyuk = boylar.max() / boylar.sum()
    print(f"   {ad:10s} {m.sum()*voksel_cm3:10.0f} {n:7d} {en_buyuk*100:14.1f}%")

# --- 2. Arter-ven temasi ----------------------------------------------------
print("\n2) ARTER-VEN TEMASI  (genis temas, tek damarin ikiye bolundugune isaret eder)")
arter_genis = ndimage.binary_dilation(arter, iterations=1)
temas = arter_genis & ven
print(f"   temas eden ven vokseli : {int(temas.sum()):,}")
print(f"   ven hacminin yuzdesi   : {temas.sum()/max(1, ven.sum())*100:.1f}%")
ortusme = arter & ven
print(f"   DOGRUDAN ortusme       : {int(ortusme.sum()):,} voksel "
      f"({'sorun yok' if ortusme.sum() == 0 else 'MASKELER CAKISIYOR'})")

# --- 3. Periferik erisim ----------------------------------------------------
akciger = None
for lob in LOBLAR:
    m, _ = yukle(lob)
    if m is not None:
        akciger = m if akciger is None else (akciger | m)

if akciger is not None and akciger.any():
    print("\n3) PERIFERIK ERISIM  (akciger icinde damara olan mesafe)")
    damar = arter | ven
    mesafe = ndimage.distance_transform_edt(~damar, sampling=zoom)
    icerde = mesafe[akciger]
    print(f"   akciger vokselinin damara medyan mesafesi : {np.median(icerde):5.1f} mm")
    print(f"   90. yuzdelik                              : {np.percentile(icerde, 90):5.1f} mm")
    print(f"   en uzak nokta                             : {icerde.max():5.1f} mm")
    print(f"   damardan 10 mm'den uzak akciger orani     : "
          f"{(icerde > 10).mean()*100:5.1f}%")

# --- 4. Kontrast ------------------------------------------------------------
if ct_yolu and os.path.isfile(ct_yolu):
    aorta, _ = yukle("aorta")
    if aorta is not None and aorta.any():
        ct = np.asarray(nib.load(ct_yolu).dataobj).astype(np.float32)
        if ct.shape == aorta.shape:
            hu = float(np.median(ct[aorta]))
            print("\n4) KONTRAST")
            print(f"   aorta medyan HU : {hu:.0f}")
            if hu > 150:
                print("   -> KONTRASTLI calisma. Arter-ven ayrimi yogunluk farkindan")
                print("      da faydalanabilir, ayrim daha guvenilirdir.")
            else:
                print("   -> KONTRASTSIZ calisma. Arter ve ven AYNI yogunlukta;")
                print("      ag ayrimi yalnizca topolojiden yapmak zorunda.")
                print("      Arter/ven etiketlerine temkinli yaklasilmali.")
        else:
            print("\n4) KONTRAST: BT ile maske boyutu uyusmuyor, atlandi.")
    else:
        print("\n4) KONTRAST: aorta maskesi yok, atlandi.")
