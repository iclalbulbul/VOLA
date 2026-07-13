"""
Kaba akciğer konturu çıkarımı (görsel bağlam amaçlı, tanısal değildir).

Gerçek bir akciğer segmentasyon modelimiz henüz yok. Bu modül, model
girdisi olarak kullanılan HU-normalize edilmiş görüntü üzerinden basit
bir yoğunluk eşiklemesi + bağlantılı bileşen analizi ile SADECE
görselleştirmeye bağlam katmak amacıyla kaba bir akciğer maskesi üretir.

Mantık:
  1) Düşük yoğunluklu (hava içeren) voxelleri eşikle
  2) Bu düşük yoğunluklu bölge hem vücut DIŞINDAKİ havayı hem de
     akciğer İÇİNDEKİ havayı içerir -- ikisini ayırt etmemiz lazım
  3) Hacmin köşelerine dokunan bağlantılı bölge, büyük ihtimalle
     vücut dışı havadır (BT hacminin kenarları genelde boşluktur)
  4) Bu "dış" bölgeyi çıkardıktan sonra kalan en büyük 1-2 bağlantılı
     bölge, sol ve sağ akciğere karşılık gelir
"""

import numpy as np
from scipy import ndimage


def get_lung_context_mask(image_np: np.ndarray, hu_min: float, hu_max: float,
                            target_hu: float = -500.0, max_components: int = 2) -> np.ndarray:
    """Kaba akciğer maskesi döndürür (bool array, image_np ile aynı boyutta).

    image_np: model girdisi olan, 0-1 aralığına normalize edilmiş görüntü
    hu_min, hu_max: config.yaml'daki preprocessing.hu_window_min/max (normalize etmek için)
    target_hu: akciğer/hava sayılacak HU eşiği (tipik olarak -500 civarı kullanılır)
    """
    # HU eşiğini, görüntünün normalize edildiği [0,1] aralığına çeviriyoruz
    norm_threshold = (target_hu - hu_min) / (hu_max - hu_min)

    low_density = image_np < norm_threshold

    # Bağlantılı bileşenleri etiketle (her ayrı "ada" farklı bir numara alır)
    labeled, num_features = ndimage.label(low_density)

    if num_features == 0:
        print("[UYARI] Düşük yoğunluklu bölge bulunamadı, akciğer konturu çıkarılamadı.")
        return np.zeros_like(image_np, dtype=bool)

    # Hacmin 8 köşesindeki etiketleri topla -- bunlar büyük ihtimalle "dış hava"
    d, h, w = labeled.shape
    corners = [
        labeled[0, 0, 0], labeled[0, 0, w-1], labeled[0, h-1, 0], labeled[0, h-1, w-1],
        labeled[d-1, 0, 0], labeled[d-1, 0, w-1], labeled[d-1, h-1, 0], labeled[d-1, h-1, w-1],
    ]
    outside_labels = set(c for c in corners if c != 0)  # 0 = arka plan, o zaten dahil değil

    # Dış hava olmayan, boş da olmayan bileşenlerin boyutlarını say
    component_sizes = ndimage.sum(low_density, labeled, range(1, num_features + 1))
    candidates = [
        (i + 1, size) for i, size in enumerate(component_sizes)
        if (i + 1) not in outside_labels
    ]

    if not candidates:
        print("[UYARI] Dış hava ayıklandıktan sonra akciğer adayı kalmadı.")
        return np.zeros_like(image_np, dtype=bool)

    # En büyük N bileşeni seç (sol + sağ akciğer)
    candidates.sort(key=lambda x: x[1], reverse=True)
    top_labels = [label_id for label_id, _ in candidates[:max_components]]

    lung_mask = np.isin(labeled, top_labels)

    # Küçük delikleri doldurup pürüzsüzleştir (mesh daha temiz görünsün)
    lung_mask = ndimage.binary_fill_holes(lung_mask)

    return lung_mask