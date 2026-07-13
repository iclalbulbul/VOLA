"""
Segmentasyon maskesini 3B yüzeye (mesh) çevirme.

Mantık:
  Elimizde her voxel'in 0 (arka plan), 1 (akciğer), 2 (hava yolu), 3 (damar),
  4 (tümör) gibi bir etiket taşıdığı 3B bir dizi (numpy array) var.

  Marching Cubes algoritması, bu dizide belirli bir eşik değerini (örn. "tümör
  etiketi = 4 olan yerler") geçen sınırları tarayarak küçük üçgenlerden oluşan
  pürüzsüz bir yüzey üretir. scikit-image bu algoritmayı hazır sağlıyor.

  Her yapı (akciğer, damar, tümör...) için AYRI bir mesh üretiyoruz ki
  görselleştirme aşamasında her birine farklı renk/saydamlık verebilelim.
"""

import os
import numpy as np
from skimage import measure
import pyvista as pv


def label_to_mesh(mask: np.ndarray, label_value: int, spacing: tuple[float, float, float]):
    """Tek bir etiket değeri için marching cubes uygular, PyVista mesh döndürür.

    mask: 3B numpy array (segmentasyon çıktısı, argmax alınmış hali)
    label_value: hangi sınıfın yüzeyini çıkaracağız (config.yaml -> visualization.structures)
    spacing: voxel'in gerçek dünya boyutu (mm) -- gerçekçi ölçek için şart
    """
    binary_mask = (mask == label_value).astype(np.uint8)

    if binary_mask.sum() == 0:
        print(f"[UYARI] Etiket {label_value} için hiç voxel bulunamadı, mesh üretilmedi.")
        return None

    # marching_cubes eşik değeri 0.5: binary maskede 0/1 sınırından yüzey çıkarır
    verts, faces, normals, _ = measure.marching_cubes(
        binary_mask, level=0.5, spacing=spacing
    )

    # PyVista'nın beklediği yüz formatı: [3, i0, i1, i2, 3, i0, i1, i2, ...]
    faces_pv = np.hstack([[3, *f] for f in faces]).astype(np.int64)
    mesh = pv.PolyData(verts, faces_pv)
    mesh = mesh.smooth(n_iter=15)  # voxel'den kaynaklanan "merdiven" görünümünü yumuşat

    return mesh


def export_all_structures(mask: np.ndarray, spacing: tuple, structures_cfg: dict, output_dir: str):
    """config.yaml -> visualization.structures altındaki her yapı için mesh üretip
    .stl olarak kaydeder. Unity/Blender gibi programlara doğrudan import edilebilir."""
    os.makedirs(output_dir, exist_ok=True)
    meshes = {}

    for name, props in structures_cfg.items():
        mesh = label_to_mesh(mask, props["label_value"], spacing)
        if mesh is not None:
            out_path = os.path.join(output_dir, f"{name}.stl")
            mesh.save(out_path)
            print(f"  ✓ {name}: {out_path}  ({mesh.n_points} nokta, {mesh.n_cells} üçgen)")
            meshes[name] = mesh

    return meshes
