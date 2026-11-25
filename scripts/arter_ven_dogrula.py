"""Arter/ven ayrimini ANATOMIK KURALLA bagimsiz olarak dogrular.

SORUN
-----
Agin "arter" dedigi sey gercekten arter mi? Elimizde damar etiketli referans
veri yok, dolayisiyla dogrudan olcemiyoruz. Tutarlilik testleri (baglantililik,
cakisma, periferik erisim) bir HATAYI dislayabiliyor ama DOGRULUGU
kanitlayamiyordu.

COZUM: BRONKOARTERIYEL ESLESME
------------------------------
Anatomide sert bir kural var: pulmoner ARTERLER bronsa eslik eder -- her
segmental bronsun yaninda ona eslik eden bir arter seyreder (bronkoarteriyel
cift). VENLER ise intersegmentaldir, bronstan bagimsiz, segmentler ARASINDAN
gecer.

Bu kural bagimsiz bir dogrulama sagliyor: TotalSegmentator'in damar gorevi
bizim hava yolu maskemizi girdi olarak KULLANMIYOR. Yani iki ayri kaynak.
Agin arter/ven ayrimi dogruysa, arter vokselleri hava yoluna sistematik
olarak daha yakin olmali.

Beklenen: arter medyan mesafesi < ven medyan mesafesi, belirgin farkla.
Fark yoksa veya tersse ayrim guvenilmezdir.

KALIBRE KONTROLU
----------------
Buyuk merkezi damarlar hem arter hem ven icin hilusa yakindir; ham
karsilastirma bu yuzden yaniltici olabilir. Bu yuzden olcum damar YARICAPINA
gore de ayrilir: ince (periferik) damarlarda kuralin en net gorulmesi gerekir.

Kullanim:
    python scripts/arter_ven_dogrula.py outputs/totalseg_temp
"""
import os
import sys

import nibabel as nib
import numpy as np
from scipy import ndimage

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


arter, n_art = yukle("lung_arteries")
ven, _ = yukle("lung_veins")
hava, _ = yukle("lung_airways")
if arter is None or ven is None or hava is None:
    raise SystemExit("arter / ven / hava yolu maskesi eksik")

zoom = n_art.header.get_zooms()[:3]

akciger = None
for lob in LOBLAR:
    m, _ = yukle(lob)
    if m is not None:
        akciger = m if akciger is None else (akciger | m)
if akciger is None:
    raise SystemExit("lob maskesi yok")

# Olcum AKCIGER ICINDE yapilir: hiler ve mediastinal kisimlarda bronkoarteriyel
# eslesme kurali zaten gecerli degil, oralari karsilastirmayi bulandiriyor.
hava_mesafe = ndimage.distance_transform_edt(~hava, sampling=zoom)

# Damar yaricapi: damarin KENDI icindeki mesafe donusumunun tepe degeri.
arter_yaricap = ndimage.distance_transform_edt(arter, sampling=zoom)
ven_yaricap = ndimage.distance_transform_edt(ven, sampling=zoom)

a_ic = arter & akciger
v_ic = ven & akciger
print(f"akciger icindeki arter vokseli : {int(a_ic.sum()):,}")
print(f"akciger icindeki ven vokseli   : {int(v_ic.sum()):,}\n")

print("HAVA YOLUNA MESAFE  (bronkoarteriyel eslesme: arter daha YAKIN olmali)")
print(f"{'kalibre':18s} {'arter medyan':>13s} {'ven medyan':>12s} {'fark':>8s} {'sonuc':>10s}")
print("-" * 68)

dilimler = [("tumu", 0.0, 99.0), ("ince  (< 2 mm)", 0.0, 2.0),
            ("orta  (2-4 mm)", 2.0, 4.0), ("kalin (> 4 mm)", 4.0, 99.0)]

sonuclar = []
for ad, alt, ust in dilimler:
    a_sec = a_ic & (arter_yaricap >= alt) & (arter_yaricap < ust)
    v_sec = v_ic & (ven_yaricap >= alt) & (ven_yaricap < ust)
    if a_sec.sum() < 100 or v_sec.sum() < 100:
        print(f"{ad:18s} {'yetersiz voksel':>35s}")
        continue
    a_med = float(np.median(hava_mesafe[a_sec]))
    v_med = float(np.median(hava_mesafe[v_sec]))
    fark = v_med - a_med
    yorum = "BEKLENEN" if fark > 0.5 else ("ters!" if fark < -0.5 else "ayrim yok")
    sonuclar.append((ad, a_med, v_med, fark, yorum))
    print(f"{ad:18s} {a_med:12.1f}  {v_med:11.1f} {fark:+8.1f} {yorum:>10s}")

print()
if sonuclar:
    # Istatistiksel guc: medyan farki orneklem buyuklugune gore anlamli mi?
    from scipy import stats
    a_hepsi = hava_mesafe[a_ic]
    v_hepsi = hava_mesafe[v_ic]
    u, p = stats.mannwhitneyu(a_hepsi, v_hepsi, alternative="less")
    print(f"Mann-Whitney U (arter < ven): p = {p:.2e}")
    # Etki buyuklugu: rank-biserial korelasyon
    n1, n2 = len(a_hepsi), len(v_hepsi)
    rb = 1 - 2 * u / (n1 * n2)
    print(f"Etki buyuklugu (rank-biserial): {rb:+.3f}")
    print()
    if p < 0.001 and sonuclar[0][3] > 0.5:
        print("SONUC: Arter vokselleri hava yoluna anlamli bicimde DAHA YAKIN.")
        print("       Bronkoarteriyel eslesme kurali saglaniyor -- agin")
        print("       arter/ven ayrimi bagimsiz anatomik kanitla destekleniyor.")
    elif sonuclar[0][3] < -0.5:
        print("SONUC: TERS -- 'arter' dedigi yapi hava yoluna daha UZAK.")
        print("       Etiketler yer degistirmis olabilir.")
    else:
        print("SONUC: Belirgin fark yok. Ayrim bu testle desteklenmiyor.")
