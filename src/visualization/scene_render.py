"""
Çoklu-yapı 3B sahne görselleştirme.

mesh_export.py ile üretilen ayrı .stl dosyalarını (akciğer, hava yolu, damar,
tümör) tek bir PyVista sahnesinde birleştirir; her birine config.yaml'daki
renk/saydamlık ayarlarını uygular.

Bu script, "hızlı doğrulama" amaçlıdır -- eğitim/segmentasyon doğru çalışıyor
mu diye göz atmak için. Nihai/gerçekçi sunum Unity tarafında yapılacak
(outputs/meshes/*.stl dosyaları doğrudan Unity'ye import edilebilir).
"""

import os
import yaml
import pyvista as pv


def render_scene(mesh_dir: str, structures_cfg: dict, screenshot_path: str = None):
    plotter = pv.Plotter(window_size=(1200, 900))
    plotter.set_background("black")

    for name, props in structures_cfg.items():
        mesh_path = os.path.join(mesh_dir, f"{name}.stl")
        if not os.path.exists(mesh_path):
            print(f"[UYARI] {mesh_path} bulunamadı, atlanıyor.")
            continue

        mesh = pv.read(mesh_path)
        plotter.add_mesh(
            mesh,
            color=props["color"],
            opacity=props["opacity"],
            smooth_shading=True,
            label=name,
        )

    plotter.add_legend()
    plotter.add_axes()
    plotter.camera_position = "iso"

    if screenshot_path:
        plotter.show(screenshot=screenshot_path)
        print(f"Ekran görüntüsü kaydedildi: {screenshot_path}")
    else:
        plotter.show()  # interaktif pencere açar (döndürme, yakınlaştırma vs.)


if __name__ == "__main__":
    with open("configs/config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    render_scene(
        mesh_dir=cfg["paths"]["mesh_output_dir"],
        structures_cfg=cfg["visualization"]["structures"],
    )
