"""Karar esigini tarayarak Dice'in en yuksek nerede oldugunu olcer.

NEDEN
-----
Model sistematik olarak EKSIK segmente ediyor: dogrulama setinde tahmin edilen
tumor voksel sayisinin gercege orani 0,305. argmax (iki sinifli softmax'ta
p>0,5 demektir) bu egilimi duzeltmiyor. Esigi dusurmek yeniden egitim
gerektirmeden tahmini buyutur; sorunun ne kadarinin esikten kaynaklandigini
olcmek icin tum esikler taranir.

train.py ile AYNI split (test_size=0.2, random_state=42) kullanilir.

Yanlilik notu: en iyi esigi dogrulama setinde secip ayni sette raporlamak
iyimser bir sonuc verir. Bu yuzden betik ayrica LEAVE-ONE-OUT tahmini de
hesaplar: her hasta icin esik DIGER hastalardan secilir, o hastada olculur.
Durust rakam budur.
"""
import json
import os
import sys
import time

import numpy as np
import torch
import yaml

PROJ = r"C:\Users\iclal\Downloads\lung_ct_project"
sys.path.insert(0, PROJ)
os.chdir(PROJ)

from monai.data import CacheDataset, DataLoader
from monai.inferers import sliding_window_inference
from sklearn.model_selection import train_test_split

from src.data.dataset import build_data_dicts
from src.data.preprocessing import get_val_transforms
from src.models.unet3d import build_model

ESIKLER = [round(0.05 * k, 2) for k in range(1, 19)]      # 0,05 ... 0,90

cfg = yaml.safe_load(open("configs/config.yaml", encoding="utf-8"))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"cihaz: {device}", flush=True)

data = build_data_dicts(cfg["paths"]["images_dir"], cfg["paths"]["labels_dir"])
_, val_files = train_test_split(data, test_size=0.2, random_state=42)
print(f"dogrulama hastasi: {len(val_files)}", flush=True)

val_ds = CacheDataset(data=val_files, transform=get_val_transforms(cfg["preprocessing"]),
                      cache_rate=0.0, num_workers=0)
val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)

model = build_model(cfg, device)
model.load_state_dict(torch.load("outputs/checkpoints/best_model.pth", map_location=device))
model.eval()

patch = cfg["preprocessing"]["patch_size"]
# dice[hasta][esik]
dice_tablo = []
start = time.time()

with torch.no_grad():
    for i, batch in enumerate(val_loader, 1):
        img = batch["image"].to(device)
        lbl = (batch["label"].to(device) == 1)

        logits = sliding_window_inference(img, patch, sw_batch_size=1, predictor=model)
        # Iki sinifli softmax: kanal 1 = tumor olasiligi
        prob = torch.softmax(logits, dim=1)[:, 1:2]

        gercek = float(lbl.sum().item())
        satir = {}
        for t in ESIKLER:
            tahmin = prob > t
            kesisim = float((tahmin & lbl).sum().item())
            toplam = float(tahmin.sum().item()) + gercek
            satir[t] = (2.0 * kesisim / toplam) if toplam > 0 else float("nan")

        dice_tablo.append(satir)
        en_iyi = max(satir, key=lambda k: satir[k])
        print(f"  [{i}/{len(val_loader)}] argmax(0,50) Dice={satir[0.5]:.4f}  |  "
              f"en iyi esik={en_iyi:.2f} Dice={satir[en_iyi]:.4f}  |  "
              f"gercek voksel={gercek:,.0f}", flush=True)

# --- Esik taramasi ozeti ---
print("", flush=True)
print("ESIK TARAMASI (dogrulama seti ortalamasi)", flush=True)
print(f"{'esik':>6}{'ortalama Dice':>15}{'medyan':>9}", flush=True)
print("-" * 30, flush=True)
ortalamalar = {}
for t in ESIKLER:
    v = [s[t] for s in dice_tablo if not np.isnan(s[t])]
    ortalamalar[t] = float(np.mean(v))
    print(f"{t:>6.2f}{np.mean(v):>15.4f}{np.median(v):>9.4f}", flush=True)

en_iyi_global = max(ortalamalar, key=lambda k: ortalamalar[k])

# --- Durust tahmin: leave-one-out esik secimi ---
loo = []
for j in range(len(dice_tablo)):
    digerleri = [s for k, s in enumerate(dice_tablo) if k != j]
    ort = {t: float(np.mean([s[t] for s in digerleri if not np.isnan(s[t])])) for t in ESIKLER}
    secilen = max(ort, key=lambda k: ort[k])
    loo.append(dice_tablo[j][secilen])

print("", flush=True)
print("=" * 62, flush=True)
print(f"argmax (p>0,50) Dice              : {ortalamalar[0.5]:.4f}", flush=True)
print(f"En iyi sabit esik                 : {en_iyi_global:.2f}", flush=True)
print(f"  o esikte Dice (iyimser)         : {ortalamalar[en_iyi_global]:.4f}", flush=True)
print(f"Leave-one-out Dice (DURUST)       : {float(np.nanmean(loo)):.4f}", flush=True)
kazanc = float(np.nanmean(loo)) - ortalamalar[0.5]
print(f"Esik duzeltmesinin net kazanci    : {kazanc:+.4f} "
      f"(%{kazanc / ortalamalar[0.5] * 100:+.0f})", flush=True)
print(f"sure                              : {time.time() - start:.0f} sn", flush=True)
print("=" * 62, flush=True)

with open("outputs/esik_taramasi.json", "w", encoding="utf-8") as f:
    json.dump({"esikler": ESIKLER,
               "hasta_basina": [{str(k): v for k, v in s.items()} for s in dice_tablo],
               "ortalamalar": {str(k): v for k, v in ortalamalar.items()},
               "en_iyi_esik": en_iyi_global,
               "loo_dice": float(np.nanmean(loo))}, f, indent=2)
