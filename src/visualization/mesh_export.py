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


def label_to_mesh(mask: np.ndarray, label_value: int, spacing: tuple[float, float, float],
                  decimate: float | None = None):
    """Tek bir etiket değeri için marching cubes uygular, PyVista mesh döndürür.

    mask: 3B numpy array (segmentasyon çıktısı, argmax alınmış hali)
    label_value: hangi sınıfın yüzeyini çıkaracağız (config.yaml -> visualization.structures)
    spacing: voxel'in gerçek dünya boyutu (mm) -- gerçekçi ölçek için şart
    decimate: 0-1 arası seyreltme oranı (0.7 = üçgenlerin %70'i atılır).
        Bronkopulmoner segmentler gibi ikincil yapılarda kullanılır: 18 segment
        seyreltilmeden 60 MB STL üretiyor ve Chromium 83 tabanlı görüntüleyiciyi
        gereksiz yere yoruyor. Loblar ve tümör seyreltilmez.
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
    # Taubin smoothing: normal Laplacian smoothing'den farklı olarak
    # yapıyı "küçültmeden" (shrinkage olmadan) yumuşatıyor -- akciğer/damar
    # gibi ince yapılarda hacim kaybını önlemek için önemli.
    mesh = mesh.smooth_taubin(n_iter=60, pass_band=0.05)

    # Ekstra ince bir Laplacian geçişi, kalan küçük pürüzleri de alır.
    mesh = mesh.smooth(n_iter=20, relaxation_factor=0.1)

    if decimate:
        # Yumuşatmadan SONRA seyreltilir: önce seyreltilirse yumuşatma
        # kaba üçgenler üzerinde çalışıp yüzeyi bozuyor.
        mesh = mesh.decimate(decimate)

    return mesh


def export_all_structures(mask: np.ndarray, spacing: tuple, structures_cfg: dict,
                          output_dir: str, decimate: float | None = None):
    """config.yaml -> visualization.structures altındaki her yapı için mesh üretip
    .stl olarak kaydeder. Unity/Blender gibi programlara doğrudan import edilebilir."""
    os.makedirs(output_dir, exist_ok=True)
    meshes = {}

    for name, props in structures_cfg.items():
        mesh = label_to_mesh(mask, props["label_value"], spacing, decimate)
        if mesh is not None:
            out_path = os.path.join(output_dir, f"{name}.stl")
            mesh.save(out_path)
            print(f"  + {name}: {out_path}  ({mesh.n_points} nokta, {mesh.n_cells} üçgen)")
            meshes[name] = mesh

    return meshes

def export_scene_as_gltf(mesh_dir: str, structures_cfg: dict, output_path: str):
    """Her yapıya, vertex color yerine GERÇEK bir glTF PBR materyali atar.
    Vertex color bazı içe aktarıcılarda (Unity'nin glTFast'ı dahil) güvenilir
    okunmuyor; materyal olarak tanımlamak evrensel olarak doğru render edilir.

    Saydamlık (opacity < 1.0) için alphaMode='BLEND' zorunludur -- yoksa
    çoğu içe aktarıcı rengi opak (mat) render eder, alfa değerini yok sayar.
    """
    import trimesh

    scene = trimesh.Scene()

    for name, props in structures_cfg.items():
        stl_path = os.path.join(mesh_dir, f"{name}.stl")
        if not os.path.exists(stl_path):
            continue

        mesh = trimesh.load(stl_path)

        color = props["color"]
        opacity = props.get("opacity", 1.0)
        rgba_float = [color[0], color[1], color[2], opacity]

        alpha_mode = "BLEND" if opacity < 1.0 else "OPAQUE"

        material = trimesh.visual.material.PBRMaterial(
            baseColorFactor=rgba_float,
            metallicFactor=0.0,
            roughnessFactor=0.6,
            alphaMode=alpha_mode,
        )
        mesh.visual = trimesh.visual.TextureVisuals(material=material)

        scene.add_geometry(mesh, node_name=name)

    scene.export(output_path)
    print(f"glTF sahnesi kaydedildi: {output_path}")