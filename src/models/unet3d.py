"""
3D U-Net model tanımı.

Sıfırdan U-Net yazmak yerine MONAI'nin hazır, test edilmiş `UNet` sınıfını
kullanıyoruz — literatürde referans alınan mimariyle birebir uyumlu, ve
kanal sayısı/derinlik gibi parametreleri config.yaml üzerinden kolayca
değiştirebiliyoruz.

Yapı özeti:
  encoder: her katmanda channels listesindeki genişlikte, strides ile küçülterek
  decoder: skip connection'larla simetrik şekilde büyüterek orijinal boyuta döner
  çıkış: out_channels kadar sınıf olasılığı (şu an: arka plan + tümör)
"""

import torch
from monai.networks.nets import UNet
from monai.networks.layers import Norm


def build_model(cfg: dict, device: torch.device) -> torch.nn.Module:
    model_cfg = cfg["model"]

    model = UNet(
        spatial_dims=3,                      # 3 boyutlu (2 olsaydı dilim-dilim çalışırdı)
        in_channels=model_cfg["in_channels"],
        out_channels=model_cfg["out_channels"],
        channels=model_cfg["channels"],
        strides=model_cfg["strides"],
        num_res_units=2,                     # her blokta 2 residual (artık) birim -> daha kararlı eğitim
        norm=Norm.INSTANCE,                  # instance normalization: küçük batch boyutlarında
                                              # (batch_size=2 gibi) batch norm'dan daha stabil çalışır
    ).to(device)

    return model


if __name__ == "__main__":
    # Hızlı bir "modelin şekli doğru mu" testi -- gerçek veri gerektirmez.
    import yaml

    with open("configs/config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Kullanılan cihaz: {device}")

    model = build_model(cfg, device)
    dummy_input = torch.randn(1, 1, *cfg["preprocessing"]["patch_size"]).to(device)
    output = model(dummy_input)
    print(f"Giriş boyutu: {dummy_input.shape}")
    print(f"Çıkış boyutu: {output.shape}")  # beklenen: (1, out_channels, 96, 96, 96)
