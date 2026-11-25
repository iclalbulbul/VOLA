"""PDF rapor üretimi.

Qt'nin kendi PDF motorunu (QPdfWriter + QTextDocument) kullanır -- reportlab
gibi ek bir bağımlılık GEREKTİRMEZ. Bu, paketleme aşamasında dağıtım
boyutunu da düşük tutar.

Rapor HTML olarak kurulur, sonra tek bir çağrıyla PDF'e basılır. 3B sahnenin
ekran görüntüsü QTextDocument'a kaynak olarak eklenir.
"""

from __future__ import annotations

import os
from datetime import datetime

from PyQt5.QtCore import QMarginsF, QSizeF, QUrl
from PyQt5.QtGui import QImage, QPageSize, QPdfWriter, QTextDocument


STYLE = """
<style>
  body   { font-family: 'Segoe UI', Arial, sans-serif; color: #1a1f28; }
  h1     { font-size: 20pt; margin: 0 0 2pt 0; }
  .sub   { color: #55606f; font-size: 9pt; margin: 0 0 14pt 0; }
  h2     { font-size: 12pt; margin: 16pt 0 6pt 0; color: #1f4f9c; }
  table  { border-collapse: collapse; width: 100%; }
  td, th { padding: 6pt 10pt; font-size: 10pt; text-align: left; }
  th     { background: #eef2f8; color: #1f4f9c; }
  .k     { color: #55606f; }
  .v     { font-weight: bold; }
  tr.alt td { background: #f6f8fb; }
  .note  { color: #7a8595; font-size: 8pt; margin-top: 18pt; }
</style>
"""


def _rows(pairs, key_class="k"):
    out = []
    for index, (key, value) in enumerate(pairs):
        cls = " class='alt'" if index % 2 else ""
        out.append(
            f"<tr{cls}><td class='{key_class}' width='190'>{key}</td>"
            f"<td class='v'>{value}</td></tr>"
        )
    return "".join(out)


def build_report_html(
    ct_path: str | None,
    measurements: dict | None,
    structures_cfg: dict | None,
    image_count: int = 0,
    lobe_qc: dict | None = None,
) -> str:
    """Raporun HTML gövdesini kurar."""
    from src.analysis.measurements import format_report_lines
    from src.analysis.yapi_adlari import yapi_gorunen_ad

    case = os.path.basename(ct_path) if ct_path else "Bilinmiyor"
    stamp = datetime.now().strftime("%d.%m.%Y  %H:%M")

    parts = [
        STYLE,
        "<h1>Akciğer BT — Tümör Analiz Raporu</h1>",
        f"<p class='sub'>Oluşturulma: {stamp}</p>",
        "<h2>İnceleme</h2>",
        f"<table>{_rows([('Görüntü dosyası', case), ('Rapor tarihi', stamp)])}</table>",
    ]

    parts.append("<h2>Tümör Ölçümleri</h2>")
    if measurements:
        parts.append(f"<table>{_rows(format_report_lines(measurements))}</table>")
    else:
        parts.append("<p>Bu görüntüde tümör tespit edilmedi.</p>")

    if structures_cfg:
        rows = "".join(
            f"<tr{' class=alt' if i % 2 else ''}><td width='190'>{yapi_gorunen_ad(name)}</td>"
            f"<td>%{int(props.get('opacity', 1) * 100)}</td></tr>"
            for i, (name, props) in enumerate(structures_cfg.items())
        )
        parts.append("<h2>Sahnedeki Yapılar</h2>")
        parts.append(
            f"<table><tr><th width='190'>Yapı</th><th>Saydamlık</th></tr>{rows}</table>"
        )

    if lobe_qc and lobe_qc.get("loblar"):
        # Modelden cikarilan lob tabloda da oyle gorunmeli: aksi halde rapor
        # kendi icinde celisiyordu -- ust satirda "saptanmadi, gosterilmiyor"
        # derken tabloda o lob hacmiyle birlikte listeleniyordu.
        devredilen = {d["lob"]: d for d in
                      (lobe_qc.get("duzeltme") or {}).get("devredilen", [])}
        satirlar = []
        for i, l in enumerate(lobe_qc["loblar"]):
            alt = " class=alt" if i % 2 else ""
            d = devredilen.get(l["ad"])
            if d:
                satirlar.append(
                    f"<tr{alt}><td width='150'>{l['etiket']}</td>"
                    f"<td width='90'>&mdash;</td><td width='90'>&mdash;</td>"
                    f"<td><b>saptanmadı</b> &nbsp;→&nbsp; ölçülen "
                    f"{l['hacim_cm3']:.0f} cm&sup3; "
                    f"{d['hedef_etiket']}'a dahil edildi</td></tr>")
            else:
                satirlar.append(
                    f"<tr{alt}><td width='150'>{l['etiket']}</td>"
                    f"<td width='90'>{l['hacim_cm3']:.0f} cm&sup3;</td>"
                    f"<td width='90'>%{l['oran'] * 100:.1f}</td>"
                    f"<td>{'%+.0f%%' % (l['sapma'] * 100)}"
                    f"{' &nbsp;<b>şüpheli</b>' if l['supheli'] else ''}</td></tr>")
        rows = "".join(satirlar)
        parts.append("<h2>Lob Hacim Denetimi</h2>")
        parts.append(
            "<table><tr><th width='150'>Lob</th><th width='90'>Hacim</th>"
            f"<th width='90'>Toplam içi</th><th>Beklenenden sapma</th></tr>{rows}</table>"
        )
        if lobe_qc.get("uyarilar"):
            uyari = "<br>".join("• " + u for u in lobe_qc["uyarilar"])
            parts.append(f"<p class='note'><b>Uyarı.</b><br>{uyari}</p>")

    if image_count:
        parts.append("<h2>3B Görünüm</h2>")
        for index in range(image_count):
            # <p> ŞART: img inline akarsa bir sonraki başlığın üstüne biniyor.
            # Genişlik A4 yazı alanına (yaklaşık 500 pt) sığacak şekilde sabit.
            parts.append(f"<p><img src='scene{index}' width='500'></p>")
            if image_count > 1:
                parts.append(
                    f"<p class='sub'>Görünüm {index + 1} / {image_count}</p>"
                )

    parts.append(
        "<p class='note'>Bu rapor otomatik segmentasyon ve derin öğrenme tabanlı "
        "tümör tahmini ile üretilmiştir. Tanısal karar için hekim değerlendirmesi "
        "gerekir.</p>"
    )
    return "".join(parts)


def save_pdf(
    output_path: str,
    ct_path: str | None,
    measurements: dict | None,
    structures_cfg: dict | None,
    scene_images: list | QImage | None = None,
    lobe_qc: dict | None = None,
) -> str:
    """Raporu PDF olarak yazar ve dosya yolunu döndürür.

    scene_images: kullanıcının yakaladığı 3B görünümler. Tek bir QImage de
    kabul edilir.
    """
    document = QTextDocument()

    if scene_images is None:
        images = []
    elif isinstance(scene_images, QImage):
        images = [scene_images]
    else:
        images = list(scene_images)
    images = [im for im in images if im is not None and not im.isNull()]

    for index, image in enumerate(images):
        # HTML içindeki <img src='sceneN'> bu kaynaklara çözümlenir.
        document.addResource(QTextDocument.ImageResource, QUrl(f"scene{index}"), image)

    document.setHtml(
        build_report_html(ct_path, measurements, structures_cfg,
                          len(images), lobe_qc)
    )

    writer = QPdfWriter(output_path)
    writer.setPageSize(QPageSize(QPageSize.A4))
    writer.setPageMargins(QMarginsF(15, 15, 15, 15))
    writer.setResolution(150)

    # Metin genişliğini sayfaya oturt, aksi halde sağdan taşar.
    page = writer.pageLayout().paintRectPixels(writer.resolution())
    document.setPageSize(QSizeF(page.width(), page.height()))

    document.print_(writer)
    return output_path
