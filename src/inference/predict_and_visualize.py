"""
Eğitilmiş modeli kullanarak bir hasta üzerinde tahmin yapma ve sonucu
3B mesh + görselleştirmeye çevirme.

Akış:
  1) Bir hastanın BT görüntüsünü oku, aynı ön işleme pipeline'ından geçir
     (eğitimde kullandığımız Spacingd/ScaleIntensityRanged ile AYNI olmalı,
     yoksa model tutarsız girdi görür)
  2) Eğitilmiş model ağırlıklarını (best_model.pth) yükle
  3) sliding_window_inference ile TÜM hacim üzerinde tahmin yap
  4) Çıkan olasılık haritasından argmax alarak kesin sınıf haritasına çevir
     (her voxel için: 0=arka plan, 1=tümör)
  5) Aynı ön işlenmiş görüntüden, basit bir HU eşiklemesiyle KABA bir
     akciğer konturu çıkar (görsel bağlam için, tanısal değildir)
  6) Akciğer + tümör maskelerini birleştirip mesh_export.py ile 3B yüzeye çevir
  7) scene_render.py ile görselleştir

Çalıştırma:
  python -m src.inference.predict_and_visualize --patient lung_003
"""
import nibabel as nib
from monai.transforms import Invertd
from src.data.preprocessing import get_val_transforms, get_inference_transforms
import os
import argparse
import yaml
import torch
import numpy as np
from monai.inferers import sliding_window_inference
from src.data.preprocessing import get_val_transforms, get_inference_transforms
from src.data.preprocessing import get_val_transforms
from src.models.unet3d import build_model
from src.visualization.mesh_export import export_all_structures
from src.visualization.scene_render import render_scene
from src.visualization.lung_context import get_lung_context_mask


def predict_single_patient(cfg: dict, patient_id: str, device: torch.device):
    """Tek bir hasta için tahmin yapar.

    Dönüş: (tumor_mask, spacing, image_np)
      tumor_mask: (D, H, W) uint8, 0=arka plan, 1=tümör
      spacing: (x, y, z) mm cinsinden voxel aralığı
      image_np: (D, H, W) float, model girdisi olan normalize edilmiş görüntü
                (akciğer konturu çıkarımı için de kullanılacak)
    """

    image_path = os.path.join(cfg["paths"]["images_dir"], f"{patient_id}.nii.gz")
    label_path = os.path.join(cfg["paths"]["labels_dir"], f"{patient_id}.nii.gz")

    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Görüntü bulunamadı: {image_path}")

    val_transforms = get_val_transforms(cfg["preprocessing"])
    data = val_transforms({"image": image_path, "label": label_path})

    image_tensor = data["image"].unsqueeze(0).to(device)

    model = build_model(cfg, device)
    checkpoint_path = os.path.join(cfg["paths"]["checkpoint_dir"], "best_model.pth")
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()

    patch_size = cfg["preprocessing"]["patch_size"]

    with torch.no_grad():
        output = sliding_window_inference(image_tensor, patch_size, sw_batch_size=1, predictor=model)

    olasilik = torch.softmax(output, dim=1)[0, 1].cpu().numpy()
    tumor_mask = _maskeye_cevir(olasilik, _tumor_esigi(cfg), _cekirdek_esigi(cfg))
    image_np = data["image"][0].numpy()
    spacing = data["image"].meta["pixdim"][1:4].tolist()

    return tumor_mask, tuple(spacing), image_np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--patient", type=str, required=True,
                         help="Hasta dosya adı, uzantısız (örn: lung_003)")
    args = parser.parse_args()

    with open("configs/config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Kullanılan cihaz: {device}")
    print(f"Tahmin yapılacak hasta: {args.patient}")

    tumor_mask, spacing, image_np = predict_single_patient(cfg, args.patient, device)

    tumor_voxel_count = int((tumor_mask == 1).sum())
    print(f"Tahmin edilen tümör voxel sayısı: {tumor_voxel_count}")
    if tumor_voxel_count == 0:
        print("[UYARI] Model bu hastada hiç tümör tahmin etmedi. "
              "Başka bir hasta deneyin ya da modelin daha fazla eğitilmesi gerekebilir.")

    print("Kaba akciğer konturu çıkarılıyor (görsel bağlam için, tanısal değildir)...")
    hu_min = cfg["preprocessing"]["hu_window_min"]
    hu_max = cfg["preprocessing"]["hu_window_max"]
    lung_mask = get_lung_context_mask(image_np, hu_min, hu_max)
    tumor_mask = postprocess_tumor_mask(tumor_mask, lung_mask)
    print(f"Akciğer konturu voxel sayısı: {int(lung_mask.sum())}")

    vis_mask = np.zeros_like(tumor_mask, dtype=np.uint8)
    vis_mask[lung_mask] = 1
    vis_mask[tumor_mask == 1] = 2

    structures_cfg = {
        "lung": {**cfg["visualization"]["multi_organ_structures"]["lung"], "label_value": 1},
        "tumor": {**cfg["visualization"]["tumor_only_structures"]["tumor"], "label_value": 2},
    }

    print("Mesh üretiliyor...")
    export_all_structures(vis_mask, spacing, structures_cfg, cfg["paths"]["mesh_output_dir"])

    print("Görselleştirme açılıyor...")
    render_scene(cfg["paths"]["mesh_output_dir"], structures_cfg)

def postprocess_tumor_mask(tumor_mask, lung_mask, min_component_size=20):
    """Tümör tahminini iyileştirir:
    1) Akciğer dışında kalan tüm 'tümör' tahminlerini eler (en büyük kazanım)
    2) Çok küçük, muhtemelen gürültü olan bağlantılı bileşenleri eler
    """
    from scipy import ndimage
    import numpy as np

    # 1) Akciğer dışını ele
    tumor_mask = tumor_mask.copy()
    tumor_mask[~lung_mask] = 0

    # 2) Küçük gürültü bileşenlerini ele
    labeled, num = ndimage.label(tumor_mask)
    if num > 0:
        sizes = ndimage.sum(tumor_mask, labeled, range(1, num + 1))
        for i, size in enumerate(sizes):
            if size < min_component_size:
                tumor_mask[labeled == (i + 1)] = 0

    return tumor_mask

def predict_from_filepath(cfg: dict, image_path: str, device: torch.device, model=None):
    """Kullanıcının seçtiği HERHANGİ bir BT dosyası için tahmin yapar.

    predict_single_patient'tan farkı: config'teki sabit veri klasörüne değil,
    verilen tam dosya yoluna bakar ve etiket dosyası gerektirmez.
    """
    inference_transforms = get_inference_transforms(cfg["preprocessing"])
    data = inference_transforms({"image": image_path})
    image_tensor = data["image"].unsqueeze(0).to(device)

    if model is None:
        model = build_model(cfg, device)
        checkpoint_path = os.path.join(cfg["paths"]["checkpoint_dir"], "best_model.pth")
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()

    patch_size = cfg["preprocessing"]["patch_size"]
    with torch.no_grad():
        output = sliding_window_inference(image_tensor, patch_size, sw_batch_size=1, predictor=model)

    olasilik = torch.softmax(output, dim=1)[0, 1].cpu().numpy()
    tumor_mask = _maskeye_cevir(olasilik, _tumor_esigi(cfg), _cekirdek_esigi(cfg))
    image_np = data["image"][0].numpy()
    spacing = data["image"].meta["pixdim"][1:4].tolist()

    return tumor_mask, tuple(spacing), image_np, model

def predict_with_probability(cfg: dict, image_path: str, device: torch.device, model=None):
    """2B kesit görselleştirmesi için: kesin maske yerine, her voxel için
    tümör OLASILIĞINI (0-1 arası, sürekli değer) döndürür -- ısı haritası
    (heatmap) çizebilmek için kesin maskeden daha zengin bilgi taşır.

    Dönüş: (image_np, tumor_prob, spacing, model)
    """
    inference_transforms = get_inference_transforms(cfg["preprocessing"])
    data = inference_transforms({"image": image_path})
    image_tensor = data["image"].unsqueeze(0).to(device)

    if model is None:
        model = build_model(cfg, device)
        checkpoint_path = os.path.join(cfg["paths"]["checkpoint_dir"], "best_model.pth")
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()

    patch_size = cfg["preprocessing"]["patch_size"]
    with torch.no_grad():
        output = sliding_window_inference(image_tensor, patch_size, sw_batch_size=1, predictor=model)
        prob = torch.softmax(output, dim=1)[0]  # (C, D, H, W)

    tumor_prob = prob[1].cpu().numpy()  # kanal 1 = tümör olasılığı
    image_np = data["image"][0].numpy()
    spacing = data["image"].meta["pixdim"][1:4].tolist()

    return image_np, tumor_prob, tuple(spacing), model

def _tumor_esigi(cfg: dict) -> float:
    """Karar esigini yapilandirmadan okur; yoksa argmax davranisina doner."""
    return float(cfg.get("inference", {}).get("tumor_threshold", 0.5))


def _cekirdek_esigi(cfg: dict) -> float:
    """Histerezis cekirdek esigi; 0 ise histerezis kapalidir."""
    return float(cfg.get("inference", {}).get("tumor_core_threshold", 0.0))


def _maskeye_cevir(olasilik, esik: float, cekirdek: float = 0.0):
    """Tumor olasiligini ikili maskeye cevirir (histerezis esikleme).

    Iki sinifli softmax'ta argmax, p>0,50 ile aynidir. Esigi ayri tutmak
    modelin eksik segmentasyon egilimini duzeltmeyi mumkun kildi, ama
    dusuk esik yanlis pozitifleri de artiriyordu.

    NEDEN HISTEREZIS: dogrulama setinde her tahmin bileseni olculdu --
    GERCEK tumor bilesenlerinde maksimum olasilik medyan 0,970 iken SAHTE
    lekelerde 0,214. Yani sahte lekeler dusuk guvenli yayvan bulasmalar;
    gercek tumorun icinde yuksek guvenli bir cekirdek var. Dusuk esik
    lekenin SINIRINI belirler (hacim dogru kalsin), cekirdek esigi lekenin
    KABULUNU belirler (sahteler elensin).

    13 hastalik dogrulama setinde olculdu (lob filtresi uygulanmis):

        esik 0,05 cekirdeksiz  -> tespit %75,0 | 5,0 YP/hasta | hacim 0,691
        esik 0,05 cekirdek 0,20 -> tespit %75,0 | 2,5 YP/hasta | hacim 0,689
        esik 0,05 cekirdek 0,25 -> tespit %68,8 | 2,4 YP/hasta | hacim 0,688

    0,20 secildi: tespit oranini ve hacmi HIC bozmadan yanlis pozitifleri
    yariya indiriyor. 0,25'te bir lezyon kayboluyor, sinir tam orada.

    Olcum: scripts/klinik_metrikler.py, scripts/yanlis_pozitif_analizi.py
    """
    maske = (olasilik > esik).astype(np.uint8)
    if cekirdek <= 0:
        return maske

    from scipy import ndimage
    etiket, n = ndimage.label(maske)
    if n == 0:
        return maske
    # Her bilesenin en yuksek olasiligi; cekirdegi olmayan bilesen atilir.
    en_yuksek = ndimage.maximum(olasilik, etiket, index=range(1, n + 1))
    kalanlar = [i + 1 for i, v in enumerate(en_yuksek) if v >= cekirdek]
    atilan = n - len(kalanlar)
    if atilan:
        maske = np.isin(etiket, kalanlar).astype(np.uint8)
        print(f"Histerezis: {atilan}/{n} bilesen cekirdeksiz oldugu icin atildi "
              f"(cekirdek esigi {cekirdek})")
    return maske


def predict_full_resolution(cfg: dict, image_path: str, device: torch.device, model=None):
    """Tahmini üretir ve ORİJİNAL BT çözünürlüğüne geri hizalar.

    Yöntem: MONAI'nin Invertd'i yerine elle 'zoom' -- çünkü tek fark spacing
    değişimi (crop kullanmıyoruz), bu da basit bir oransal yeniden
    örneklemeyle geri alınabilir.
    """
    from scipy.ndimage import zoom
    from src.data.preprocessing import get_inference_transforms_full

    inference_transforms = get_inference_transforms_full(cfg["preprocessing"])
    data = inference_transforms({"image": image_path})
    image_tensor = data["image"].unsqueeze(0).to(device)

    if model is None:
        model = build_model(cfg, device)
        checkpoint_path = os.path.join(cfg["paths"]["checkpoint_dir"], "best_model.pth")
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()

    patch_size = cfg["preprocessing"]["patch_size"]
    with torch.no_grad():
        output = sliding_window_inference(image_tensor, patch_size, sw_batch_size=1, predictor=model)
        prob = torch.softmax(output, dim=1)[0].cpu().numpy()  # (C, D', H', W')

    orig_img = nib.load(image_path)
    orig_shape = orig_img.shape  # (D, H, W) -- hastanın orijinal voxel sayısı
    spacing = orig_img.header.get_zooms()[:3]

    zoom_factors = [o / p for o, p in zip(orig_shape, prob.shape[1:])]
    full_res_prob = np.stack([
        zoom(prob[c], zoom_factors, order=1) for c in range(prob.shape[0])
    ])
    # Kanal 1 = tumor olasiligi. argmax yerine yapilandirilabilir esik:
    # bkz. configs/config.yaml -> inference.tumor_threshold
    full_res_mask = _maskeye_cevir(full_res_prob[1], _tumor_esigi(cfg), _cekirdek_esigi(cfg))

    return full_res_mask, tuple(spacing), model

if __name__ == "__main__":
    main()