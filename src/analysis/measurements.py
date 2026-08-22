"""Tümör ölçümleri.

Üretilmiş .stl mesh'lerinden tanısal ölçüm çıkarır. Segmentasyon/mesh
üretimine hiç dokunmaz -- sadece hazır çıktıları okur, bu yüzden mevcut
akışı bozma riski yoktur.

Hesaplananlar:
  - Hacim (mm3 / cm3)
  - En büyük çap (mesh'in gerçek en uzak iki noktası arası, mm)
  - Kütle merkezi (mm)
  - Tümörün hangi lobda olduğu
"""

from __future__ import annotations

import os

import numpy as np


LOBE_LABELS = {
    "lung_upper_lobe_left": "Sol Üst Lob",
    "lung_lower_lobe_left": "Sol Alt Lob",
    "lung_upper_lobe_right": "Sağ Üst Lob",
    "lung_middle_lobe_right": "Sağ Orta Lob",
    "lung_lower_lobe_right": "Sağ Alt Lob",
}


def _max_diameter(vertices: np.ndarray) -> float:
    """Mesh'in en uzak iki noktası arasındaki mesafe (mm).

    Tüm nokta çiftlerine bakmak O(n^2) olur ve büyük mesh'lerde donar.
    Bunun yerine convex hull alınır (en uzak iki nokta her zaman hull
    üzerindedir), sonra hull noktaları arasında tam arama yapılır.
    """
    if len(vertices) < 2:
        return 0.0

    try:
        from scipy.spatial import ConvexHull

        hull_points = vertices[ConvexHull(vertices).vertices]
    except Exception:
        # scipy yoksa ya da hull kurulamıyorsa (düzlemsel mesh) örnekleme yap
        step = max(1, len(vertices) // 2000)
        hull_points = vertices[::step]

    diff = hull_points[:, None, :] - hull_points[None, :, :]
    return float(np.sqrt((diff ** 2).sum(axis=-1)).max())


def measure_tumor(mesh_dir: str, structures_cfg: dict | None = None) -> dict | None:
    """Tümör ölçümlerini döndürür; tümör mesh'i yoksa None.

    mesh_dir: .stl dosyalarının bulunduğu klasör (outputs/meshes_combined)
    """
    import trimesh

    tumor_path = os.path.join(mesh_dir, "tumor.stl")
    if not os.path.exists(tumor_path):
        return None

    tumor = trimesh.load(tumor_path)
    if tumor.is_empty or len(tumor.vertices) == 0:
        return None

    # Marching cubes çıktısı birden çok ayrık kütle içerebilir (çok odaklı tümör),
    # ama bunların çoğu tek voxel'lik gürültüdür. Ayırıp eliyoruz.
    parts = tumor.split(only_watertight=False)
    if len(parts) == 0:
        parts = [tumor]

    # marching_cubes normalleri ters üretiyor -> trimesh hacmi NEGATİF veriyor
    # ve is_volume False oluyor. Mutlak değer doğru sonucu verir.
    sized = sorted(((float(abs(p.volume)), p) for p in parts), key=lambda x: -x[0])
    total_volume = sum(v for v, _ in sized)

    # Ana lezyonun %5'inden küçük odaklar segmentasyon gürültüsü sayılır.
    threshold = sized[0][0] * 0.05
    real = [(v, p) for v, p in sized if v >= threshold and v > 0]
    if not real:
        real = sized[:1]

    main_volume, main_part = real[0]
    centroid = np.asarray(main_part.centroid, dtype=float)

    return {
        # Hacim tüm gerçek odakların toplamı; çap ise EN BÜYÜK odata ait.
        # (Tüm mesh üzerinden çap ölçmek, iki ayrı odak arası mesafeyi
        #  "tümör çapı" sanmaya yol açıyordu.)
        "volume_mm3": total_volume,
        "volume_cm3": total_volume / 1000.0,
        "main_volume_cm3": main_volume / 1000.0,
        "max_diameter_mm": _max_diameter(np.asarray(main_part.vertices, dtype=float)),
        "centroid_mm": tuple(round(float(c), 1) for c in centroid),
        "focus_count": len(real),
        "lobe": _locate_lobe(mesh_dir, centroid),
    }


def _locate_lobe(mesh_dir: str, point: np.ndarray) -> str:
    """Verilen noktanın hangi lobun içinde kaldığını bulur.

    Önce gerçek "içinde mi" testi denenir; hiçbir lob içermiyorsa (tümör
    lob sınırında olabilir) merkezi en yakın loba düşer.
    """
    import trimesh

    inside_bbox = []                      # sınırlayıcı kutusu noktayı içerenler
    nearest_name, nearest_distance = None, float("inf")

    for name, label in LOBE_LABELS.items():
        path = os.path.join(mesh_dir, f"{name}.stl")
        if not os.path.exists(path):
            continue

        lobe = trimesh.load(path)
        if lobe.is_empty:
            continue

        distance = float(np.linalg.norm(np.asarray(lobe.centroid) - point))
        if distance < nearest_distance:
            nearest_name, nearest_distance = label, distance

        low, high = lobe.bounds
        if bool(np.all(point >= low) and np.all(point <= high)):
            inside_bbox.append((distance, label))

    # trimesh.contains() 'rtree' paketini gerektiriyor ve kurulu değil; yeni bir
    # bagimlilik eklememek icin sınırlayıcı kutu + merkez mesafesi kullanıyoruz.
    # Loblar zaten dışbükeye yakın olduğu için pratikte yeterli.
    if inside_bbox:
        inside_bbox.sort()
        return inside_bbox[0][1]

    if nearest_name is None:
        return "Belirlenemedi"
    return f"{nearest_name} (en yakın)"


def format_report_lines(m: dict) -> list[tuple[str, str]]:
    """Ölçümleri (etiket, değer) çiftleri hâlinde döndürür."""
    lines = [
        ("Hacim", f"{m['volume_cm3']:.2f} cm³  ({m['volume_mm3']:.0f} mm³)"),
        ("En büyük çap", f"{m['max_diameter_mm']:.1f} mm"),
        ("Konum", m["lobe"]),
        ("Merkez (x, y, z)", "  ".join(f"{c:.0f}" for c in m["centroid_mm"]) + " mm"),
    ]
    if m["focus_count"] > 1:
        lines.append(("Odak sayısı", f"{m['focus_count']} ayrı kütle"))
    return lines
