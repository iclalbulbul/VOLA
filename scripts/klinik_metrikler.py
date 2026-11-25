"""Lezyon tespit orani ve hacim hatasini olcer.

NEDEN
-----
Dice tek basina bu is icin yaniltici olabiliyor. Model bir lezyonu BULUP
sinirini cimri cizdiginde Dice dusuk cikar, ama klinik olarak onemli olan
soru "lezyon bulundu mu" cevabi EVET'tir. Ayni sekilde hacim hatasi, Dice'in
gizledigi sistematik egilimi dogrudan gosterir.

Olculen uc sey:

1. LEZYON TESPIT ORANI (duyarlilik, lezyon bazinda)
   Gercek maskedeki her bagli bilesen ayri bir lezyondur. Bir lezyon,
   tahminle ORTUSUYORSA bulunmus sayilir. Iki esikle raporlanir:
     - gevsek : en az 1 voksel ortusme
     - siki   : lezyon hacminin en az %10'u ortusuyor
   Ikisi birden verilir cunku "1 voksel degdi" ile "anlamli ortusme" farkli
   seylerdir ve hangisinin klinik karsiligi oldugunu radyolog soyler.

2. HACIM HATASI
   Tahmin edilen hacim / gercek hacim. Ortalama mutlak yuzde hata (MAPE) ve
   YANLILIK (bias) ayri ayri verilir: yanlilik, modelin sistematik olarak
   eksik mi fazla mi segmente ettigini gosterir, MAPE bunu gizler.

3. HASTA BASINA YANLIS POZITIF ODAK
   Gercekteki hicbir lezyonla ortusmeyen tahmin bilesenleri. Esigi dusurmenin
   faturasi budur ve ayrica olculmesi gerekir.

Egitimle AYNI split (test_size=0.2, random_state=42) kullanilir.

Kullanim:
    python scripts/klinik_metrikler.py                # varsayilan esikler
    python scripts/klinik_metrikler.py 0.05 0.10 0.50
"""
import json
import os
import sys
import time

import numpy as np
import torch
import yaml
from scipy import ndimage

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ)
os.chdir(PROJ)

from monai.data import CacheDataset, DataLoader
from monai.inferers import sliding_window_inference
from sklearn.model_selection import train_test_split

from src.data.dataset import build_data_dicts
from src.data.preprocessing import get_val_transforms
from src.models.unet3d import build_model
from src.visualization.lung_context import get_lung_context_mask

# Gurultu adaciklari gercek bir "odak" sayilmamali; cikarim hattindaki
# postprocess_tumor_mask ile ayni esik kullanilir.
MIN_BILESEN = 20
SIKI_ORTUSME = 0.10          # lezyon hacminin %10'u

# Esik argumani iki bicimde verilebilir:
#   0.05        -> tek esik (cekirdek yok)
#   0.05:0.30   -> HISTEREZIS: leke 0,05 ile buyur, ancak icinde P>=0,30 olan
#                  bir cekirdek varsa KABUL et.
#
# Histerezis neden: olculdu, esik 0,05'te gercek tumor bilesenlerinin maksimum
# olasiligi medyan 0,970 iken sahte lekelerde 0,214. Yani sahte lekeler dusuk
# guvenli yayvan bulasmalar; gercek tumorun icinde yuksek guvenli bir cekirdek
# var. Dusuk esik siniri genis tutar (hacim dogru kalsin), cekirdek esigi
# lekeyi kabul eder.
def _esik_coz(metin):
    if ":" in metin:
        a, b = metin.split(":", 1)
        return (float(a), float(b))
    return (float(metin), 0.0)


esikler = [_esik_coz(a) for a in sys.argv[1:]] or [(0.05, 0.0), (0.10, 0.0), (0.50, 0.0)]

cfg = yaml.safe_load(open("configs/config.yaml", encoding="utf-8"))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
spacing = cfg["preprocessing"]["target_spacing"]
voksel_mm3 = float(np.prod(spacing))
print(f"cihaz: {device} | voksel hacmi: {voksel_mm3:.3f} mm3", flush=True)

data = build_data_dicts(cfg["paths"]["images_dir"], cfg["paths"]["labels_dir"])
_, val_files = train_test_split(data, test_size=0.2, random_state=42)
print(f"dogrulama hastasi: {len(val_files)}", flush=True)

val_ds = CacheDataset(data=val_files, transform=get_val_transforms(cfg["preprocessing"]),
                      cache_rate=0.0, num_workers=0)
val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)

# --- Lob maskeleri ----------------------------------------------------------
# scripts/lob_maskesi_uret.py ile uretilir. AYNI val transform zincirinden
# gecirilir ki metrik uzayina (Spacingd sonrasi) hizalansin; "label" anahtari
# kullanilir cunku zincir ona nearest interpolasyon uyguluyor -- maskede ara
# deger uretmek sahte sinir yaratirdi.
LOB_DIR = "outputs/val_loblar"
lob_loader = None
if os.path.isdir(LOB_DIR):
    lob_files = []
    for k in val_files:
        ad = os.path.basename(k["image"]).replace(".nii.gz", "")
        yol = os.path.join(LOB_DIR, f"{ad}_lob.nii.gz")
        if os.path.isfile(yol):
            lob_files.append({"image": k["image"], "label": yol})
    if len(lob_files) == len(val_files):
        lob_ds = CacheDataset(data=lob_files,
                              transform=get_val_transforms(cfg["preprocessing"]),
                              cache_rate=0.0, num_workers=0)
        lob_loader = DataLoader(lob_ds, batch_size=1, shuffle=False, num_workers=0)
        print(f"lob maskesi: {len(lob_files)} hasta icin kullanilacak", flush=True)
    else:
        print(f"[UYARI] lob maskesi eksik ({len(lob_files)}/{len(val_files)}), "
              f"filtre UYGULANMAYACAK", flush=True)
else:
    print("[UYARI] lob maskesi klasoru yok, filtre UYGULANMAYACAK", flush=True)

model = build_model(cfg, device)
model.load_state_dict(torch.load("outputs/checkpoints/best_model.pth", map_location=device))
model.eval()
patch = cfg["preprocessing"]["patch_size"]


def bilesenleri_ayir(maske, min_boy=MIN_BILESEN):
    """Bagli bilesenleri etiketler, cok kucukleri atar."""
    etiket, n = ndimage.label(maske)
    tutulan = []
    for i in range(1, n + 1):
        boy = int((etiket == i).sum())
        if boy >= min_boy:
            tutulan.append((i, boy))
    return etiket, tutulan


def _ad(e):
    return f"{e[0]}" if e[1] <= 0 else f"{e[0]}:{e[1]}"


sonuc = {_ad(e): [] for e in esikler}
basla = time.time()

lob_iter = iter(lob_loader) if lob_loader is not None else None

with torch.no_grad():
    for idx, batch in enumerate(val_loader, start=1):
        img = batch["image"].to(device)
        gercek = batch["label"].numpy()[0, 0].astype(np.uint8)

        logits = sliding_window_inference(img, patch, 1, model)
        olasilik = torch.softmax(logits, dim=1)[0, 1].cpu().numpy()

        # DIKKAT -- BURADA HU TABANLI AKCIGER MASKESI KULLANILMAZ.
        #
        # get_lung_context_mask akcigeri HU < -500 ile buluyor. Tumor yumusak
        # dokudur (~0...+60 HU), yani o esigin DISINDA kalir; plevraya veya
        # mediastene dayanan tumor bir "delik" degil GIRINTI olusturdugu icin
        # binary_fill_holes da onu kurtarmaz. Maske uygulandiginda olculdu:
        #
        #     filtresiz          : tespit %81,2 | hacim medyan orani 0,890
        #     HU maskesi ile     : tespit %25,0 | hacim medyan orani 0,117
        #
        # Yani filtre yanlis pozitifi degil TUMORU eliyordu. Gercek cikarim
        # hatti (combine_full_scene) TotalSegmentator LOB maskelerini kullanir
        # ve burada da o kullanilir. Tumor plevraya dayanabildigi icin birlesim
        # 3 adim genisletilir -- hattaki _tumor_maskesini_temizle ile ayni.
        akciger = None
        if lob_iter is not None:
            lob_batch = next(lob_iter)
            lob = lob_batch["label"].numpy()[0, 0] > 0.5
            if lob.shape == gercek.shape:
                akciger = ndimage.binary_dilation(lob, iterations=3)
            else:
                print(f"      [UYARI] lob boyutu uyusmuyor "
                      f"{lob.shape} != {gercek.shape}, filtre atlandi", flush=True)

        # Gercek lezyonlar bir kez cikarilir, her esikte yeniden kullanilir.
        g_etiket, g_lezyonlar = bilesenleri_ayir(gercek)
        gercek_voksel = int(gercek.sum())

        for esik, cekirdek in esikler:
            tahmin = (olasilik > esik).astype(np.uint8)
            if akciger is not None:
                tahmin[~akciger] = 0
            t_etiket, t_bilesenler = bilesenleri_ayir(tahmin)
            if cekirdek > 0:
                # Histerezis: icinde P >= cekirdek olan voksel bulunmayan
                # bilesenler atilir. Lekenin SINIRI dusuk esikten gelir,
                # KABULU cekirdekten.
                t_bilesenler = [(i, b) for i, b in t_bilesenler
                                if olasilik[t_etiket == i].max() >= cekirdek]
            # Kucuk/cekirdeksiz bilesenler atildiktan SONRAKI tahmin maskesi
            temiz = np.isin(t_etiket, [i for i, _ in t_bilesenler])

            bulunan_gevsek = bulunan_siki = 0
            for i, boy in g_lezyonlar:
                lezyon = (g_etiket == i)
                ortusme = int((temiz & lezyon).sum())
                if ortusme >= 1:
                    bulunan_gevsek += 1
                if ortusme >= SIKI_ORTUSME * boy:
                    bulunan_siki += 1

            # Hicbir gercek lezyonla ortusmeyen tahmin bilesenleri
            yanlis_pozitif = 0
            for i, _ in t_bilesenler:
                if not (gercek[t_etiket == i].any()):
                    yanlis_pozitif += 1

            tahmin_voksel = int(temiz.sum())
            sonuc[_ad((esik, cekirdek))].append({
                "hasta": os.path.basename(val_files[idx - 1]["image"]),
                "gercek_lezyon": len(g_lezyonlar),
                "bulunan_gevsek": bulunan_gevsek,
                "bulunan_siki": bulunan_siki,
                "yanlis_pozitif_odak": yanlis_pozitif,
                "gercek_mm3": gercek_voksel * voksel_mm3,
                "tahmin_mm3": tahmin_voksel * voksel_mm3,
            })

        print(f"  [{idx}/{len(val_files)}] {time.time()-basla:.0f} sn", flush=True)

print()
ozet = {}
for e in esikler:
    kayitlar = sonuc[_ad(e)]
    toplam_lezyon = sum(k["gercek_lezyon"] for k in kayitlar)
    gevsek = sum(k["bulunan_gevsek"] for k in kayitlar)
    siki = sum(k["bulunan_siki"] for k in kayitlar)
    fp = sum(k["yanlis_pozitif_odak"] for k in kayitlar)

    # Hacim hatasi yalnizca gercek tumoru olan hastalarda anlamli
    oranlar = [k["tahmin_mm3"] / k["gercek_mm3"] for k in kayitlar if k["gercek_mm3"] > 0]
    mape = float(np.mean([abs(o - 1) for o in oranlar]) * 100)
    yanlilik = float((np.mean(oranlar) - 1) * 100)
    medyan_oran = float(np.median(oranlar))

    ozet[_ad(e)] = {
        "lezyon_sayisi": toplam_lezyon,
        "tespit_gevsek": gevsek / toplam_lezyon,
        "tespit_siki": siki / toplam_lezyon,
        "yanlis_pozitif_toplam": fp,
        "yanlis_pozitif_hasta_basina": fp / len(kayitlar),
        "hacim_mape_yuzde": mape,
        "hacim_yanlilik_yuzde": yanlilik,
        "hacim_oran_medyan": medyan_oran,
    }
    print(f"esik {_ad(e)}")
    print(f"  lezyon tespit (>=1 voksel) : {gevsek}/{toplam_lezyon} = {gevsek/toplam_lezyon:.1%}")
    print(f"  lezyon tespit (>=%10)      : {siki}/{toplam_lezyon} = {siki/toplam_lezyon:.1%}")
    print(f"  yanlis pozitif odak        : {fp} toplam, hasta basina {fp/len(kayitlar):.1f}")
    print(f"  hacim MAPE                 : {mape:.0f}%")
    print(f"  hacim yanliligi            : {yanlilik:+.0f}%  (eksi = eksik segmentasyon)")
    print(f"  tahmin/gercek medyan       : {medyan_oran:.3f}")
    print()

with open("outputs/klinik_metrikler.json", "w", encoding="utf8") as f:
    json.dump({"ozet": ozet, "hasta_basina": sonuc}, f, ensure_ascii=False, indent=2)
print("yazildi: outputs/klinik_metrikler.json")
