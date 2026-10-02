"""Markdown belgelerini PDF'e cevirir.

Qt'nin kendi PDF motorunu kullanir (QPdfWriter + QTextDocument) -- projede
zaten PyQt5 oldugu icin ek bagimlilik gerekmez.

Markdown -> HTML donusumu `markdown` paketiyle yapilir; QTextDocument'in
kendi setMarkdown()'i yerine bu yol secildi cunku tablolara ve kod
bloklarina CSS uygulanabiliyor.

Kullanim:
    python packaging/md_to_pdf.py docs/SAVUNMA_RAPORU.md
    python packaging/md_to_pdf.py docs/*.md -o cikti_klasoru
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from datetime import datetime

from PyQt5.QtCore import QMarginsF, QSizeF, QUrl
from PyQt5.QtGui import QImage, QPageSize, QPdfWriter, QTextDocument
from PyQt5.QtWidgets import QApplication

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# DIKKAT: vola_logo.png icindeki "VOLA" yazisi BEYAZ (koyu tema icin).
# PDF beyaz zeminde oldugundan yazi kayboluyor -- yalnizca sembol kullanilir.
LOGO = os.path.join(ROOT, "assets", "vola_mark.png")

# Qt'nin zengin metin motoru CSS'in SINIRLI bir alt kumesini destekler.
# border-collapse, flex, grid gibi ozellikler calismaz; asagidakiler calisir.
STYLE = """
<style>
  body     { font-family: 'Segoe UI', Arial, sans-serif; font-size: 10.5pt;
             color: #1a1f28; line-height: 165%; }
  h1       { font-size: 20pt; color: #12161c; margin: 18pt 0 8pt 0; }
  h2       { font-size: 15pt; color: #1f4f9c; margin: 16pt 0 6pt 0; }
  h3       { font-size: 12pt; color: #2a3140; margin: 12pt 0 4pt 0; }
  h4       { font-size: 11pt; color: #3a4452; margin: 10pt 0 4pt 0; }
  p        { margin: 7pt 0; }
  li       { margin: 4pt 0; }
  code     { font-family: Consolas, 'Courier New', monospace; font-size: 9pt;
             background-color: #f0f3f7; color: #1f4f9c; }
  pre      { font-family: Consolas, 'Courier New', monospace; font-size: 8.5pt;
             background-color: #f6f8fb; color: #1a1f28;
             padding: 8pt; margin: 8pt 0; }
  table    { margin: 8pt 0; }
  th       { background-color: #eef2f8; color: #1f4f9c; font-weight: bold;
             text-align: left; }
  td       { vertical-align: top; }
  blockquote { color: #55606f; margin: 8pt 0 8pt 16pt; }
  hr       { color: #dde4ed; }
  a        { color: #1f4f9c; }
</style>
"""


def markdown_to_html(md_text: str) -> str:
    import markdown

    html = markdown.markdown(
        md_text,
        extensions=["tables", "fenced_code", "sane_lists", "attr_list"],
    )

    # Qt tablo kenarliklarini CSS'ten degil HTML ozniteliginden okuyor.
    html = html.replace(
        "<table>", '<table border="1" cellpadding="5" cellspacing="0" width="100%">'
    )

    # Markdown'daki "---" yatay cizgi, Qt'de cok kalin cikiyor; inceltiyoruz.
    html = html.replace("<hr />", '<hr style="height:1px;" />')

    # Qt zengin metin motoru baslik margin'lerini guvenilir uygulamiyor;
    # metin sikisik cikiyordu. Basliklarin onune bos paragraf ekliyoruz.
    html = re.sub(r"<h2", '<p style="font-size:4pt">&nbsp;</p><h2', html)
    html = re.sub(r"<h3", '<p style="font-size:3pt">&nbsp;</p><h3', html)

    # Ana bolumler (A, B, C ...) yeni sayfadan baslasin -- bolum ortasinda
    # sayfa kirilmasi savunma belgesinde kotu duruyor.
    html = re.sub(
        r'<p style="font-size:4pt">&nbsp;</p><h2[^>]*>([A-H]\.)',
        r'<p style="page-break-before: always;">&nbsp;</p><h2>',
        html,
    )

    return html


def build_cover(title: str, subtitle: str, has_logo: bool) -> str:
    stamp = datetime.now().strftime("%d.%m.%Y")
    logo_tag = "<p><img src='logo' width='200'></p>" if has_logo else ""
    return f"""
    <div align="center">
      <p>&nbsp;</p><p>&nbsp;</p>
      {logo_tag}
      <p><font size="7" color="#12161c"><b>{title}</b></font></p>
      <p><font size="4" color="#55606f">{subtitle}</font></p>
      <p>&nbsp;</p>
      <p><font size="3" color="#1f4f9c">AI &amp; 3D Respiratory Simulation</font></p>
      <p>&nbsp;</p><p>&nbsp;</p>
      <p><font size="3" color="#7a8595">{stamp}</font></p>
    </div>
    <p style="page-break-after: always;">&nbsp;</p>
    """


def guess_title(md_text: str, fallback: str) -> tuple:
    """Belgenin ilk H1'ini baslik, hemen altindaki kalin satiri alt baslik sayar."""
    title = fallback
    subtitle = ""

    h1 = re.search(r"^#\s+(.+)$", md_text, re.M)
    if h1:
        title = h1.group(1).strip()

    bold = re.search(r"^\*\*(.+?)\*\*\s*$", md_text, re.M)
    if bold:
        subtitle = bold.group(1).strip()

    return title, subtitle


def convert(md_path: str, out_dir: str | None = None) -> str:
    md_text = open(md_path, encoding="utf-8").read()
    title, subtitle = guess_title(md_text, os.path.basename(md_path))

    document = QTextDocument()

    has_logo = os.path.exists(LOGO)
    if has_logo:
        image = QImage(LOGO)
        if image.isNull():
            has_logo = False
        else:
            document.addResource(QTextDocument.ImageResource, QUrl("logo"), image)

    body = markdown_to_html(md_text)
    document.setHtml(STYLE + build_cover(title, subtitle, has_logo) + body)

    writer = QPdfWriter(
        os.path.join(out_dir or os.path.dirname(md_path),
                     os.path.splitext(os.path.basename(md_path))[0] + ".pdf")
    )
    writer.setPageSize(QPageSize(QPageSize.A4))
    writer.setPageMargins(QMarginsF(18, 16, 18, 16))
    writer.setResolution(150)
    writer.setTitle(title)
    writer.setCreator("VOLA")

    # Metin genisligini sayfaya oturt; aksi halde saga tasar.
    page = writer.pageLayout().paintRectPixels(writer.resolution())
    document.setPageSize(QSizeF(page.width(), page.height()))

    document.print_(writer)

    out_path = writer.title() and os.path.join(
        out_dir or os.path.dirname(md_path),
        os.path.splitext(os.path.basename(md_path))[0] + ".pdf")
    return out_path, document.pageCount()


def main(argv):
    parser = argparse.ArgumentParser(description="Markdown -> PDF")
    parser.add_argument("files", nargs="+", help="Donusturulecek .md dosyalari")
    parser.add_argument("-o", "--out", default=None, help="Cikti klasoru")
    args = parser.parse_args(argv[1:])

    app = QApplication([])  # QTextDocument icin gerekli

    if args.out:
        os.makedirs(args.out, exist_ok=True)

    for path in args.files:
        if not os.path.exists(path):
            print(f"[ATLANDI] bulunamadi: {path}")
            continue
        out_path, pages = convert(path, args.out)
        size = os.path.getsize(out_path) / 1024
        print(f"  {os.path.basename(path):28} -> {os.path.basename(out_path):28} "
              f"{pages:3} sayfa  {size:7,.0f} KB")

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
