"""
Eğitim döngüsü.

Çalıştırma:  python -m src.training.train

Akış:
  1) config.yaml oku
  2) DataLoader'ları kur (data/raw altında veri olması gerekir)
  3) Modeli kur, GPU'ya taşı
  4) Dice + CrossEntropy kayıp fonksiyonu ile eğit
  5) Her val_interval epoch'ta Dice metriği ile doğrulama yap
  6) En iyi modeli outputs/checkpoints/ altına kaydet
"""

import os
import yaml
import torch
from torch.optim import Adam
from monai.losses import DiceCELoss
from monai.metrics import DiceMetric
from monai.inferers import sliding_window_inference
from monai.data import decollate_batch
from monai.transforms import AsDiscrete
from tqdm import tqdm

from src.data.dataset import get_dataloaders
from src.models.unet3d import build_model


def main():
    with open("configs/config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Kullanılan cihaz: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    os.makedirs(cfg["paths"]["checkpoint_dir"], exist_ok=True)

    # --- Veri ---
    train_loader, val_loader = get_dataloaders(cfg)

    # --- Model / Kayıp / Optimizer ---
    model = build_model(cfg, device)
    loss_fn = DiceCELoss(to_onehot_y=True, softmax=True)
    optimizer = Adam(model.parameters(), lr=cfg["training"]["learning_rate"])
    dice_metric = DiceMetric(include_background=False, reduction="mean")

    post_pred = AsDiscrete(argmax=True, to_onehot=cfg["model"]["out_channels"])
    post_label = AsDiscrete(to_onehot=cfg["model"]["out_channels"])

    best_dice = -1.0
    patch_size = cfg["preprocessing"]["patch_size"]

    for epoch in range(cfg["training"]["num_epochs"]):
        model.train()
        epoch_loss = 0.0

        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{cfg['training']['num_epochs']}"):
            images, labels = batch["image"].to(device), batch["label"].to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = loss_fn(outputs, labels)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(train_loader)
        print(f"  Ortalama eğitim kaybı: {avg_loss:.4f}")

        # --- Doğrulama ---
        if (epoch + 1) % cfg["training"]["val_interval"] == 0:
            model.eval()
            with torch.no_grad():
                for val_batch in val_loader:
                    val_images = val_batch["image"].to(device)
                    val_labels = val_batch["label"].to(device)

                    # Tüm hacim GPU'ya sığmayabileceği için kayan-pencere (sliding window) inference
                    val_outputs = sliding_window_inference(
                        val_images, patch_size, sw_batch_size=1, predictor=model
                    )

                    val_outputs_list = [post_pred(i) for i in decollate_batch(val_outputs)]
                    val_labels_list = [post_label(i) for i in decollate_batch(val_labels)]
                    dice_metric(y_pred=val_outputs_list, y=val_labels_list)

                mean_dice = dice_metric.aggregate().item()
                dice_metric.reset()
                print(f"  Doğrulama Dice skoru: {mean_dice:.4f}")

                if mean_dice > best_dice:
                    best_dice = mean_dice
                    ckpt_path = os.path.join(cfg["paths"]["checkpoint_dir"], "best_model.pth")
                    torch.save(model.state_dict(), ckpt_path)
                    print(f"  + Yeni en iyi model kaydedildi: {ckpt_path} (Dice={best_dice:.4f})")

    print(f"Eğitim tamamlandı. En iyi doğrulama Dice skoru: {best_dice:.4f}")


if __name__ == "__main__":
    main()
