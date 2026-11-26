"""Sistemin GUNCEL yapilandirmasiyla tam basarim olcumu.

NEDEN YENIDEN OLCUYORUZ
-----------------------
Elimizdeki Dice rakami (0,3135) histerezis esiklemeden ONCE olculmustu.
O tarihten sonra cikarim hattinda iki sey degisti:
  - histerezis kabul esigi (cekirdek 0,20)
  - akciger filtresi olarak TotalSegmentator lob maskeleri
Bu yuzden guncel Dice/F1 bilinmiyor. Bu betik hepsini ayni kosuda uretir.

OLCULEN METRIKLER
-----------------
VOKSEL DUZEYI (segmentasyon kalitesi)
  Dice / F1   : 2TP / (2TP + FP + FN)   -- segmentasyonda ikisi AYNI seydir
  IoU         : TP / (TP + FP + FN)     -- Jaccard
  Duyarlilik  : TP / (TP + FN)          -- gercek tumorun ne kadarini buldu
  Kesinlik    : TP / (TP + FP)          -- bulduğunun ne kadari gercek
  Ozgulluk    : TN / (TN + FP)          -- akciger icinde hesaplanir, yoksa
                                           arka plan hacmi ezip 0,999 verir

LEZYON DUZEYI (klinik kullanim)
  Tespit orani (>=1 voksel ve >=%10 ortusme)
  Hasta basina yanlis pozitif odak

HACIM
  Medyan tahmin/gercek orani, ortalama mutlak yuzde hata, yanlilik

ORTALAMA ALMA
-------------
Iki tur ortalama raporlanir ve ikisi FARKLI seyler soyler:
  hasta-makro : her hastanin Dice'i ayri hesaplanip ortalanir. Kucuk tumorlu
                hastalar buyuk tumorlulerle esit agirlikta olur. Literaturde
                standart olan budur.
  havuz-mikro : tum hastalarin TP/FP/FN'i toplanip tek Dice hesaplanir.
                Buyuk tumorler agir basar; "toplamda ne kadar dogru voksel"
                sorusunu cevaplar.

Kullanim:
    python scripts/basarim_olcumu.py
    python scripts/basarim_olcumu.py 0.05:0.20 0.05:0 0.5:0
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
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from monai.data import CacheDataset, DataLoader
from monai.inferers import sliding_window_inference
from sklearn.model_selection import train_test_split

from src.data.dataset import build_data_dicts
from src.data.preprocessing import get_val_transforms
from src.models.unet3d import build_model

MIN_BILESEN = 20
SIKI_ORTUSME = 0.10
LOB_DIR = "outputs/val_loblar"

cfg = yaml.safe_load(open("configs/config.yaml", encoding="utf-8"))
VARSAYILAN = (float(cfg["inference"]["tumor_threshold"]),
              float(cfg["inference"].get("tumor_core_threshold", 0.0)))


def coz(metin):
    if ":" in metin:
        a, b = metin.split(":", 1)
        return float(a), float(b)
    return float(metin), 0.0


ayarlar = [coz(a) for a in sys.argv[1:]] or [VARSAYILAN]
ad = lambda e: f"{e[0]}" + (f" + cekirdek {e[1]}" if e[1] > 0 else " (cekirdeksiz)")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
voksel_mm3 = float(np.prod(cfg["preprocessing"]["target_spacing"]))
print(f"cihaz: {device} | voksel {voksel_mm3:.3f} mm3")

data = build_data_dicts(cfg["paths"]["images_dir"], cfg["paths"]["labels_dir"])
_, val_files = train_test_split(data, test_size=0.2, random_state=42)
tf = get_val_transforms(cfg["preprocessing"])
val_loader = DataLoader(CacheDataset(data=val_files, transform=tf, cache_rate=0.0,
                                     num_workers=0), batch_size=1, shuffle=False)

lob_files = [{"image": k["image"],
              "label": os.path.join(LOB_DIR,
                                    os.path.basename(k["image"]).replace(".nii.gz", "") + "_lob.nii.gz")}
             for k in val_files]
if any(not os.path.isfile(d["label"]) for d in lob_files):
    raise SystemExit("lob maskeleri eksik -- once scripts/lob_maskesi_uret.py")
lob_loader = DataLoader(CacheDataset(data=lob_files, transform=tf, cache_rate=0.0,
                                     num_workers=0), batch_size=1, shuffle=False)

model = build_model(cfg, device)
model.load_state_dict(torch.load("outputs/checkpoints/best_model.pth", map_location=device))
model.eval()
patch = cfg["preprocessing"]["patch_size"]

sonuc = {ad(e): [] for e in ayarlar}
basla = time.time()

with torch.no_grad():
    for idx, (batch, lb) in enumerate(zip(val_loader, lob_loader), start=1):
        img = batch["image"].to(device)
        gercek = batch["label"].numpy()[0, 0] > 0.5
        akciger = ndimage.binary_dilation(lb["label"].numpy()[0, 0] > 0.5, iterations=3)
        olasilik = torch.softmax(sliding_window_inference(img, patch, 1, model),
                                 dim=1)[0, 1].cpu().numpy()

        g_etiket, gn = ndimage.label(gercek)
        g_lezyonlar = [(i, int((g_etiket == i).sum())) for i in range(1, gn + 1)]
        g_lezyonlar = [(i, b) for i, b in g_lezyonlar if b >= MIN_BILESEN]

        for esik, cekirdek in ayarlar:
            t = (olasilik > esik) & akciger
            etiket, n = ndimage.label(t)
            tut = []
            for i in range(1, n + 1):
                yer = etiket == i
                if yer.sum() < MIN_BILESEN:
                    continue
                if cekirdek > 0 and olasilik[yer].max() < cekirdek:
                    continue
                tut.append(i)
            tahmin = np.isin(etiket, tut)

            TP = int((tahmin & gercek).sum())
            FP = int((tahmin & ~gercek).sum())
            FN = int((~tahmin & gercek).sum())
            TN = int((~tahmin & ~gercek & akciger).sum())

            gevsek = siki = 0
            for i, boy in g_lezyonlar:
                lez = g_etiket == i
                ort = int((tahmin & lez).sum())
                gevsek += ort >= 1
                siki += ort >= SIKI_ORTUSME * boy
            yp = sum(1 for i in tut if not gercek[etiket == i].any())

            sonuc[ad((esik, cekirdek))].append({
                "hasta": os.path.basename(val_files[idx - 1]["image"]).replace(".nii.gz", ""),
                "TP": TP, "FP": FP, "FN": FN, "TN": TN,
                "lezyon": len(g_lezyonlar), "gevsek": gevsek, "siki": siki,
                "yanlis_pozitif": yp,
                "gercek_mm3": int(gercek.sum()) * voksel_mm3,
                "tahmin_mm3": int(tahmin.sum()) * voksel_mm3,
            })
        print(f"  [{idx}/{len(val_files)}] {time.time()-basla:.0f} sn", flush=True)


def guvenli(a, b):
    return a / b if b else 0.0


ozet = {}
for e in ayarlar:
    k = sonuc[ad(e)]
    # --- hasta-makro ---
    dice_h = [guvenli(2 * r["TP"], 2 * r["TP"] + r["FP"] + r["FN"]) for r in k]
    iou_h = [guvenli(r["TP"], r["TP"] + r["FP"] + r["FN"]) for r in k]
    duy_h = [guvenli(r["TP"], r["TP"] + r["FN"]) for r in k]
    kes_h = [guvenli(r["TP"], r["TP"] + r["FP"]) for r in k]
    ozg_h = [guvenli(r["TN"], r["TN"] + r["FP"]) for r in k]
    # --- havuz-mikro ---
    TP = sum(r["TP"] for r in k); FP = sum(r["FP"] for r in k)
    FN = sum(r["FN"] for r in k); TN = sum(r["TN"] for r in k)
    lez = sum(r["lezyon"] for r in k)
    oranlar = [r["tahmin_mm3"] / r["gercek_mm3"] for r in k if r["gercek_mm3"] > 0]

    o = {
        "dice_makro": float(np.mean(dice_h)), "dice_std": float(np.std(dice_h)),
        "dice_mikro": guvenli(2 * TP, 2 * TP + FP + FN),
        "iou_makro": float(np.mean(iou_h)),
        "duyarlilik_makro": float(np.mean(duy_h)), "duyarlilik_mikro": guvenli(TP, TP + FN),
        "kesinlik_makro": float(np.mean(kes_h)), "kesinlik_mikro": guvenli(TP, TP + FP),
        "ozgulluk_makro": float(np.mean(ozg_h)),
        "lezyon_tespit_gevsek": guvenli(sum(r["gevsek"] for r in k), lez),
        "lezyon_tespit_siki": guvenli(sum(r["siki"] for r in k), lez),
        "lezyon_sayisi": lez,
        "yanlis_pozitif_hasta_basina": sum(r["yanlis_pozitif"] for r in k) / len(k),
        "hacim_medyan_oran": float(np.median(oranlar)),
        "hacim_mape": float(np.mean([abs(x - 1) for x in oranlar]) * 100),
        "dice_min": float(np.min(dice_h)), "dice_maks": float(np.max(dice_h)),
    }
    ozet[ad(e)] = o

    print(f"\n{'='*64}\nAYAR: esik {ad(e)}   ({len(k)} hasta, {lez} lezyon)\n{'='*64}")
    print("VOKSEL DUZEYI          hasta-makro        havuz-mikro")
    print(f"  Dice / F1            {o['dice_makro']:.4f} (±{o['dice_std']:.3f})   {o['dice_mikro']:.4f}")
    print(f"  IoU (Jaccard)        {o['iou_makro']:.4f}")
    print(f"  Duyarlilik (recall)  {o['duyarlilik_makro']:.4f}            {o['duyarlilik_mikro']:.4f}")
    print(f"  Kesinlik (precision) {o['kesinlik_makro']:.4f}            {o['kesinlik_mikro']:.4f}")
    print(f"  Ozgulluk (akciger)   {o['ozgulluk_makro']:.4f}")
    print(f"  Dice araligi         {o['dice_min']:.4f} - {o['dice_maks']:.4f}")
    print("LEZYON DUZEYI")
    print(f"  Tespit (>=1 voksel)  {o['lezyon_tespit_gevsek']*100:.1f}%")
    print(f"  Tespit (>=%10)       {o['lezyon_tespit_siki']*100:.1f}%")
    print(f"  Yanlis pozitif/hasta {o['yanlis_pozitif_hasta_basina']:.1f}")
    print("HACIM")
    print(f"  Tahmin/gercek medyan {o['hacim_medyan_oran']:.3f}")
    print(f"  Ortalama mutlak hata %{o['hacim_mape']:.0f}")

with open("outputs/basarim_olcumu.json", "w", encoding="utf8") as f:
    json.dump({"ozet": ozet, "hasta_basina": sonuc}, f, ensure_ascii=False, indent=2)
print("\nyazildi: outputs/basarim_olcumu.json")
