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

    # HACİM MESH'TEN DEĞİL VOKSELDEN.
    #
    # trimesh.volume yalnızca KAPALI (watertight) yüzeyde doğrudur. Küçük
    # lezyonlarda marching cubes kapalı yüzey üretemiyor ve hacim 0 dönüyor.
    # Gerçek bir hastada görüldü: rapor "Hacim 0,00 cm³" yazarken aynı satırda
    # "En büyük çap 7,3 mm" diyordu -- kendi içinde çelişkili bir çıktı.
    #
    # Çözüm: hacmi segmentasyonun kendisinden al. combine_full_scene, tümör
    # maskesinin voksel sayısını ve voksel hacmini yazıyor; bu hem kesin hem
    # her zaman mevcut. Dosya yoksa (eski çıktı) mesh hacmine düşülür.
    voksel = _voksel_olcumu(mesh_dir)
    if voksel is not None:
        total_volume = voksel["hacim_mm3"]
        main_volume = min(main_volume, total_volume) or total_volume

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


TUMOR_OLCUM_DOSYASI = "tumor_olcum.json"


def _voksel_olcumu(mesh_dir: str):
    """combine_full_scene'in yazdığı voksel tabanlı tümör ölçümünü okur."""
    import json

    yol = os.path.join(mesh_dir, TUMOR_OLCUM_DOSYASI)
    if not os.path.isfile(yol):
        return None
    try:
        with open(yol, encoding="utf8") as f:
            veri = json.load(f)
        if float(veri.get("hacim_mm3", 0)) > 0:
            return veri
    except Exception:
        pass
    return None


def _segment_adaylari() -> dict:
    """Üretilen segment mesh adlarını {dosya_adi: (lob_etiketi, S)} eşler."""
    from src.analysis.segments import LOB_SEGMENTLERI

    adaylar = {}
    for lob, etiketler in LOB_SEGMENTLERI.items():
        taraf = "sol" if lob.endswith("_left") else "sag"
        for et in etiketler:
            dosya = f"segment_{taraf}_{et.replace('+', '_')}"
            adaylar[dosya] = (LOBE_LABELS.get(lob, lob), et)
    return adaylar


def _locate_lobe(mesh_dir: str, point: np.ndarray) -> str:
    """Tümörün hangi lob ve segmentte olduğunu bulur.

    ÖNCE SEGMENTLERE bakar, lob mesh'leri artık üretilmiyor: loblar sahneden
    çıkarıldı (segmentler onları tam olarak böldüğü için sahne puslaniyordu).
    Bu fonksiyon lob .stl dosyalarını diskten okuduğu için temiz bir kurulumda
    "Belirlenemedi" döndürmeye başlamıştı -- geliştirme makinesinde eski
    çalıştırmalardan kalan dosyalar sorunu gizliyordu.

    Segmentten okumak aynı zamanda daha değerli: göğüs cerrahisi için
    "Sağ Alt Lob — S8" bilgisi yalnızca lob adından çok daha kullanışlı.

    Segment mesh'i yoksa (segment üretimi başarısız olmuş, sahne loblara
    düşmüş) eski lob davranışına geri döner.
    """
    sonuc = _en_yakin_mesh(mesh_dir, point, _segment_adaylari())
    if sonuc is not None:
        (lob_etiketi, s_no), ek = sonuc
        return f"{lob_etiketi} — {s_no}{ek}"

    sonuc = _en_yakin_mesh(mesh_dir, point,
                           {ad: etiket for ad, etiket in LOBE_LABELS.items()})
    if sonuc is None:
        return "Belirlenemedi"
    etiket, ek = sonuc
    return f"{etiket}{ek}"


def _en_yakin_mesh(mesh_dir: str, point: np.ndarray, adaylar: dict):
    """Noktayı içeren (veya en yakın) mesh'in değerini döndürür.

    Dönen: (adaylar[ad], ek_metin) veya hiç dosya yoksa None.
    ek_metin, nokta hiçbir sınırlayıcı kutuya düşmediyse " (en yakın)" olur.
    """
    import trimesh

    inside_bbox = []                      # sınırlayıcı kutusu noktayı içerenler
    nearest_value, nearest_distance = None, float("inf")

    for name, deger in adaylar.items():
        path = os.path.join(mesh_dir, f"{name}.stl")
        if not os.path.exists(path):
            continue

        mesh = trimesh.load(path)
        if mesh.is_empty:
            continue

        distance = float(np.linalg.norm(np.asarray(mesh.centroid) - point))
        if distance < nearest_distance:
            nearest_value, nearest_distance = deger, distance

        low, high = mesh.bounds
        if bool(np.all(point >= low) and np.all(point <= high)):
            inside_bbox.append((distance, deger))

    # trimesh.contains() 'rtree' paketini gerektiriyor ve kurulu değil; yeni bir
    # bagimlilik eklememek icin sınırlayıcı kutu + merkez mesafesi kullanıyoruz.
    if inside_bbox:
        inside_bbox.sort(key=lambda t: t[0])
        return inside_bbox[0][1], ""

    if nearest_value is None:
        return None
    return nearest_value, " (en yakın)"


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
