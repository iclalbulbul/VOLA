"""Her tahmin bilesenini olcup GERCEK mi SAHTE mi oldugunu etiketler.

NEDEN
-----
Olculdu: lob filtresinden sonra bile hasta basina 5,0 yanlis pozitif odak
kaliyor ve lezyon tespit orani %81,2. Yani model tumoru BULUYOR, yaninda
saglam dokuyu da isaretliyor. Dice'in dusuk kalmasinin ana sebebi bu.

Bu betik filtre ONERMEZ -- once AYIRT EDICI bir ozellik var mi diye bakar.
Her bagli bilesen icin olculur:

    boyut        : voksel sayisi
    ort_olasilik : bilesendeki ortalama P(tumor)
    maks_olasilik: en yuksek P(tumor)
    p90          : 90. yuzdelik P(tumor)
    merkezilik   : bilesen merkezinin akciger merkezine uzakligi / akciger
                   yaricapi (0 = hiler bolge, 1 = periferi)

Etiket: bilesen gercek maskeyle ORTUSUYORSA gercek (TP), yoksa sahte (FP).

Cikti outputs/yanlis_pozitif_ozellikler.json; filtre denemeleri bu dosya
uzerinden yeniden cikarim yapmadan degerlendirilebilir.

Kullanim:
    python scripts/yanlis_pozitif_analizi.py            # esik 0,05
    python scripts/yanlis_pozitif_analizi.py 0.05 0.10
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

MIN_BILESEN = 20
LOB_DIR = "outputs/val_loblar"

esikler = [float(a) for a in sys.argv[1:]] or [0.05]

cfg = yaml.safe_load(open("configs/config.yaml", encoding="utf-8"))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
voksel_mm3 = float(np.prod(cfg["preprocessing"]["target_spacing"]))

data = build_data_dicts(cfg["paths"]["images_dir"], cfg["paths"]["labels_dir"])
_, val_files = train_test_split(data, test_size=0.2, random_state=42)

tf = get_val_transforms(cfg["preprocessing"])
val_loader = DataLoader(CacheDataset(data=val_files, transform=tf, cache_rate=0.0,
                                     num_workers=0), batch_size=1, shuffle=False)

lob_files = [{"image": k["image"],
              "label": os.path.join(LOB_DIR,
                                    os.path.basename(k["image"]).replace(".nii.gz", "") + "_lob.nii.gz")}
             for k in val_files]
eksik = [d["label"] for d in lob_files if not os.path.isfile(d["label"])]
if eksik:
    raise SystemExit(f"lob maskesi eksik: {eksik}\nonce scripts/lob_maskesi_uret.py calistirin")
lob_loader = DataLoader(CacheDataset(data=lob_files, transform=tf, cache_rate=0.0,
                                     num_workers=0), batch_size=1, shuffle=False)

model = build_model(cfg, device)
model.load_state_dict(torch.load("outputs/checkpoints/best_model.pth", map_location=device))
model.eval()
patch = cfg["preprocessing"]["patch_size"]

kayitlar = []
basla = time.time()

with torch.no_grad():
    for idx, (batch, lb) in enumerate(zip(val_loader, lob_loader), start=1):
        img = batch["image"].to(device)
        gercek = batch["label"].numpy()[0, 0] > 0.5
        lob = lb["label"].numpy()[0, 0] > 0.5
        akciger = ndimage.binary_dilation(lob, iterations=3)

        olasilik = torch.softmax(sliding_window_inference(img, patch, 1, model),
                                 dim=1)[0, 1].cpu().numpy()

        # Merkezilik icin akcigerin kendi geometrisi
        lob_idx = np.array(np.nonzero(lob))
        lob_merkez = lob_idx.mean(axis=1)
        lob_yaricap = float(np.linalg.norm(lob_idx - lob_merkez[:, None], axis=0).max())

        ad = os.path.basename(val_files[idx - 1]["image"]).replace(".nii.gz", "")
        for esik in esikler:
            tahmin = (olasilik > esik) & akciger
            etiket, n = ndimage.label(tahmin)
            for i in range(1, n + 1):
                yer = (etiket == i)
                boy = int(yer.sum())
                if boy < MIN_BILESEN:
                    continue
                p = olasilik[yer]
                merkez = np.array(np.nonzero(yer)).mean(axis=1)
                kayitlar.append({
                    "hasta": ad,
                    "esik": esik,
                    "gercek": bool((yer & gercek).any()),
                    "boyut": boy,
                    "mm3": boy * voksel_mm3,
                    "ort_olasilik": float(p.mean()),
                    "maks_olasilik": float(p.max()),
                    "p90": float(np.percentile(p, 90)),
                    "merkezilik": float(np.linalg.norm(merkez - lob_merkez) / lob_yaricap),
                })
        print(f"  [{idx}/{len(val_files)}] {ad}  {time.time()-basla:.0f} sn", flush=True)

with open("outputs/yanlis_pozitif_ozellikler.json", "w", encoding="utf8") as f:
    json.dump(kayitlar, f, ensure_ascii=False, indent=2)

print(f"\n{len(kayitlar)} bilesen yazildi: outputs/yanlis_pozitif_ozellikler.json\n")

for esik in esikler:
    alt = [k for k in kayitlar if k["esik"] == esik]
    tp = [k for k in alt if k["gercek"]]
    fp = [k for k in alt if not k["gercek"]]
    print(f"=== esik {esik}: {len(tp)} gercek, {len(fp)} sahte bilesen ===")
    for ad, anahtar in [("boyut (voksel)", "boyut"), ("ort olasilik", "ort_olasilik"),
                        ("maks olasilik", "maks_olasilik"), ("p90", "p90"),
                        ("merkezilik", "merkezilik")]:
        g = np.array([k[anahtar] for k in tp], dtype=float)
        s = np.array([k[anahtar] for k in fp], dtype=float)
        print(f"  {ad:16s} gercek medyan {np.median(g):9.3f} | "
              f"sahte medyan {np.median(s):9.3f}")
    print()
