"""Egitilmis modelin dogrulama setindeki Dice skorunu olcer.

train.py ile AYNI split (test_size=0.2, random_state=42) kullanilir ki
olculen deger egitimdeki 'best' ile karsilastirilabilir olsun.
"""
import os
import sys
import time

import numpy as np
import torch
import yaml

PROJ = r"C:\Users\iclal\Downloads\lung_ct_project"
sys.path.insert(0, PROJ)
os.chdir(PROJ)

from monai.data import CacheDataset, DataLoader, decollate_batch
from monai.inferers import sliding_window_inference
from monai.metrics import DiceMetric
from monai.transforms import AsDiscrete
from sklearn.model_selection import train_test_split

from src.data.dataset import build_data_dicts
from src.data.preprocessing import get_val_transforms
from src.models.unet3d import build_model

cfg = yaml.safe_load(open("configs/config.yaml", encoding="utf-8"))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"cihaz: {device}", flush=True)

data = build_data_dicts(cfg["paths"]["images_dir"], cfg["paths"]["labels_dir"])
_, val_files = train_test_split(data, test_size=0.2, random_state=42)
print(f"toplam hasta: {len(data)} | dogrulama: {len(val_files)}", flush=True)

val_ds = CacheDataset(data=val_files, transform=get_val_transforms(cfg["preprocessing"]),
                      cache_rate=0.0, num_workers=0)
val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)

model = build_model(cfg, device)
model.load_state_dict(torch.load("outputs/checkpoints/best_model.pth", map_location=device))
model.eval()

dice_metric = DiceMetric(include_background=False, reduction="mean")
post_pred = AsDiscrete(argmax=True, to_onehot=cfg["model"]["out_channels"])
post_label = AsDiscrete(to_onehot=cfg["model"]["out_channels"])
patch = cfg["preprocessing"]["patch_size"]

per_case = []
start = time.time()

with torch.no_grad():
    for i, batch in enumerate(val_loader, 1):
        img = batch["image"].to(device)
        lbl = batch["label"].to(device)

        out = sliding_window_inference(img, patch, sw_batch_size=1, predictor=model)

        preds = [post_pred(x) for x in decollate_batch(out)]
        labels = [post_label(x) for x in decollate_batch(lbl)]
        dice_metric(y_pred=preds, y=labels)

        case = dice_metric.aggregate().item()
        tumor_voxels = int((lbl == 1).sum().item())
        pred_voxels = int(torch.argmax(out, dim=1).sum().item())
        print(f"  [{i}/{len(val_loader)}] kumulatif Dice={case:.4f} "
              f"| gercek tumor voxel={tumor_voxels:,} | tahmin={pred_voxels:,}", flush=True)
        per_case.append(case)

mean_dice = dice_metric.aggregate().item()
print("", flush=True)
print("=" * 58, flush=True)
print(f"DOGRULAMA DICE (ortalama) : {mean_dice:.4f}", flush=True)
print(f"hasta sayisi              : {len(val_files)}", flush=True)
print(f"sure                      : {time.time()-start:.0f} sn", flush=True)
print("=" * 58, flush=True)
