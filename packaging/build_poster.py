"""A3 boyutunda kullanma kilavuzu posteri uretir (PNG + PDF).

A3 dikey, 150 DPI -> 1754 x 2480 piksel. Baskiya uygun olsun diye acik
zemin kullanilir; ekran goruntuleri koyu oldugu icin kontrast yuksek olur.

Kullanim:
    python packaging/build_poster.py <goruntu_klasoru> <cikti_klasoru>
"""

from __future__ import annotations

import os
import sys

from PIL import Image, ImageDraw, ImageFont

# --- A3, 150 DPI ---------------------------------------------------------
DPI = 150
W, H = 1754, 2480

MARGIN = 70
HEADER_H = 250
COL_GAP = 40
COL_W = (W - 2 * MARGIN - COL_GAP) // 2

# --- Renkler -------------------------------------------------------------
INK = (26, 31, 40)
MUTED = (98, 110, 128)
ACCENT = (31, 79, 156)
TEAL = (32, 178, 170)
PAPER = (255, 255, 255)
CARD = (246, 248, 251)
LINE = (222, 228, 237)
DARK = (18, 22, 28)


def font(size, bold=False):
    names = ("segoeuib.ttf", "seguisb.ttf", "arialbd.ttf") if bold else ("segoeui.ttf", "arial.ttf")
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


F_TITLE = font(64, True)
F_SUB = font(24)
F_STEP_NO = font(34, True)
F_STEP = font(30, True)
F_BODY = font(21)
F_SMALL = font(18)
F_TIP = font(20)
F_TIPB = font(21, True)


def wrap(draw, text, f, width):
    """Metni verilen genislige gore satirlara boler."""
    lines, line = [], ""
    for word in text.split():
        probe = f"{line} {word}".strip()
        if draw.textbbox((0, 0), probe, font=f)[2] <= width:
            line = probe
        else:
            if line:
                lines.append(line)
            line = word
    if line:
        lines.append(line)
    return lines


def fit_image(path, box_w, box_h):
    """Goruntuyu kutuya sigdirir (oran korunur)."""
    if not os.path.exists(path):
        return None
    im = Image.open(path).convert("RGB")
    scale = min(box_w / im.width, box_h / im.height)
    return im.resize((max(1, int(im.width * scale)), max(1, int(im.height * scale))),
                     Image.LANCZOS)


class Poster:
    def __init__(self, img_dir):
        self.img_dir = img_dir
        self.canvas = Image.new("RGB", (W, H), PAPER)
        self.d = ImageDraw.Draw(self.canvas)

    # -- yardimcilar ------------------------------------------------------
    def text(self, xy, s, f, fill=INK):
        self.d.text(xy, s, font=f, fill=fill)

    def paste(self, im, x, y, border=True):
        self.canvas.paste(im, (x, y))
        if border:
            self.d.rectangle([x, y, x + im.width - 1, y + im.height - 1], outline=LINE)

    # -- bolumler ---------------------------------------------------------
    def header(self):
        self.d.rectangle([0, 0, W, HEADER_H], fill=DARK)

        logo = fit_image(os.path.join(self.img_dir, "logo.png"), 300, 170)
        if logo:
            self.canvas.paste(logo, (MARGIN, (HEADER_H - logo.height) // 2), logo.convert("RGBA"))
            x = MARGIN + logo.width + 45
        else:
            x = MARGIN

        self.text((x, 62), "KULLANMA KILAVUZU", F_TITLE, PAPER)
        self.text((x, 140), "Akciğer BT görüntülerinden otonom tümör tespiti ve 3B görselleştirme",
                  F_SUB, (150, 162, 182))
        self.text((x, 176), "Adım adım kullanım · A3 referans posteri", F_SUB, (110, 122, 142))
        self.d.rectangle([0, HEADER_H - 6, W, HEADER_H], fill=TEAL)

    def step(self, x, y, number, title, body, image=None, img_h=300, bullets=None):
        """Tek bir adim karti cizer, kartin ALT y degerini dondurur."""
        inner = COL_W - 44
        start_y = y

        # numara dairesi
        r = 24
        self.d.ellipse([x, y + 2, x + 2 * r, y + 2 + 2 * r], fill=ACCENT)
        no = str(number)
        bb = self.d.textbbox((0, 0), no, font=F_STEP_NO)
        self.d.text((x + r - bb[2] / 2, y + 2 + r - bb[3] / 2 - 4), no,
                    font=F_STEP_NO, fill=PAPER)

        # baslik
        tx = x + 2 * r + 18
        for i, line in enumerate(wrap(self.d, title, F_STEP, COL_W - (2 * r + 18))):
            self.text((tx, y + 6 + i * 36), line, F_STEP, INK)
            y += 0 if i == 0 else 36
        y += 56

        # aciklama
        for line in wrap(self.d, body, F_BODY, inner):
            self.text((x + 6, y), line, F_BODY, MUTED)
            y += 28
        y += 6

        # maddeler
        if bullets:
            for b in bullets:
                self.d.ellipse([x + 12, y + 10, x + 18, y + 16], fill=TEAL)
                for j, line in enumerate(wrap(self.d, b, F_SMALL, inner - 34)):
                    self.text((x + 30, y + (0 if j == 0 else 24)), line, F_SMALL, INK)
                    y += 0 if j == 0 else 24
                y += 28
            y += 4

        # gorsel
        if image:
            im = fit_image(os.path.join(self.img_dir, image), COL_W - 12, img_h)
            if im:
                self.paste(im, x + (COL_W - im.width) // 2, y)
                y += im.height + 10

        y += 26
        self.d.line([x, y - 14, x + COL_W, y - 14], fill=LINE)
        return max(y, start_y)

    def tips(self, y):
        box_h = 205
        self.d.rounded_rectangle([MARGIN, y, W - MARGIN, y + box_h], 14,
                                 fill=CARD, outline=LINE)
        self.text((MARGIN + 30, y + 24), "İPUÇLARI VE SIK KARŞILAŞILAN DURUMLAR",
                  F_TIPB, ACCENT)

        items = [
            ("Uygulama açılmıyor gibi görünüyor",
             "İlk açılış 30–60 saniye sürer. Açılış ekranı çıkana kadar bekleyin."),
            ("İlk analizde internet gerekir",
             "TotalSegmentator model ağırlıklarını bir kez indirir (~1–2 GB)."),
            ("Analiz sırasında 3B görünüm donuyor",
             "Normaldir: ekran kartı analize ayrılır, bitince kendiliğinden döner."),
            ("CPU sürümü çok yavaş",
             "Ekran kartı olmayan bilgisayarlarda hasta başına 10–30 dakika sürebilir."),
        ]
        col_w = (W - 2 * MARGIN - 60) // 2
        for i, (head, desc) in enumerate(items):
            cx = MARGIN + 30 + (i % 2) * (col_w + 30)
            cy = y + 66 + (i // 2) * 60
            self.text((cx, cy), "› " + head, F_TIP, INK)
            for j, line in enumerate(wrap(self.d, desc, F_SMALL, col_w - 20)):
                self.text((cx + 16, cy + 26 + j * 22), line, F_SMALL, MUTED)
        return y + box_h

    def footer(self, y):
        self.d.line([MARGIN, y + 20, W - MARGIN, y + 20], fill=LINE)
        self.text((MARGIN, y + 36),
                  "VOLA — AI & 3D Respiratory Simulation", F_TIPB, INK)
        self.text((MARGIN, y + 66),
                  "Bu uygulama otomatik segmentasyon ve derin öğrenme tabanlı tümör tahmini üretir. "
                  "Tanısal karar için hekim değerlendirmesi gereklidir.", F_SMALL, MUTED)


def build(img_dir, out_dir):
    p = Poster(img_dir)
    p.header()

    left_x = MARGIN
    right_x = MARGIN + COL_W + COL_GAP
    y_l = y_r = HEADER_H + 46

    # ---------------- sol sutun ----------------
    y_l = p.step(left_x, y_l, 1, "Uygulamayı başlatın",
                 "VOLA.exe dosyasına çift tıklayın. Kurulum gerekmez. "
                 "İlk açılış 30–60 saniye sürebilir; açılış ekranı görünür.",
                 image="acilis_ekrani.png", img_h=200)

    y_l = p.step(left_x, y_l, 2, "Görüntüyü hazırlayın",
                 "Hastaneden gelen DICOM serisini uygulamanın kullandığı .nii.gz "
                 "biçimine çevirin. Elinizde zaten .nii.gz varsa bu adımı atlayın.",
                 bullets=[
                     "İşlemler panelinden “DICOM → NIfTI Dönüştür”",
                     "KLASÖR: DICOM serisi · DOSYA: tek görüntü",
                     "Dönüşüm bitince “Detaylı Sahne Oluştur” önerilir",
                 ],
                 image="islemler_kirpik.png", img_h=210)

    y_l = p.step(left_x, y_l, 3, "Analizi başlatın",
                 "“Detaylı Sahne Oluştur” → BT dosyasını seçin. Tümör tahmini ve "
                 "organ segmentasyonu birlikte çalışır; 3B görünüm analiz süresince "
                 "duraklatılır.",
                 image="tam_arayuz.png", img_h=270)

    y_l = p.step(left_x, y_l, 4, "3B sahneyi inceleyin",
                 "Yarı saydam loblar içinde damar ağacı, hava yolu ve tümör görünür.",
                 bullets=[
                     "Sol tık: döndür · Sağ tık: kaydır · Tekerlek: yakınlaştır",
                 ],
                 image="panel_3b.png", img_h=250)

    # ---------------- sag sutun ----------------
    y_r = p.step(right_x, y_r, 5, "Yapıları yönetin",
                 "Yapılar panelinden her anatomik yapıyı ayrı ayrı denetleyin.",
                 bullets=[
                     "Görünür sütunu: yapıyı gizle / göster",
                     "Saydamlık: içteki yapıları ortaya çıkarır",
                     "Renk: yapının rengini değiştirir",
                 ],
                 image="yapilar_kirpik.png", img_h=330)

    y_r = p.step(right_x, y_r, 6, "Kesit düzlemi ile içine bakın",
                 "Modeli sanal bir düzlemle kesip derindeki yapıları görün. "
                 "Eksen seçin, kaydırıcıyla düzlemi gezdirin, “Ters” ile kesilen "
                 "tarafı değiştirin.",
                 image="kesit.png", img_h=240)

    y_r = p.step(right_x, y_r, 7, "Ölçümleri okuyun",
                 "Sahne oluşunca tümör ölçümleri otomatik hesaplanır: hacim, "
                 "en büyük çap, bulunduğu lob ve odak sayısı.",
                 image="olcum.png", img_h=150)

    y_r = p.step(right_x, y_r, 8, "Rapor oluşturun",
                 "Modeli istediğiniz açıya getirip “Görüntü Yakala” deyin "
                 "(en fazla 6). Ardından “PDF Rapor Oluştur” tüm ölçümleri ve "
                 "yakaladığınız görünümleri tek belgede toplar.",
                 image="rapor_kirpik.png", img_h=250)

    y_r = p.step(right_x, y_r, 9, "VR ile inceleyin (isteğe bağlı)",
                 "“VR’da Aç” sahneyi sistem tarayıcınızda açar; sağ alttaki "
                 "ENTER VR düğmesine basın. Bilgisayara bağlı bir VR başlığı "
                 "ve Chrome/Edge gerekir.")

    # Kutu her zaman iceriğin ALTINA gelmeli; ustune binerse adim metinleri
    # okunmaz hale geliyordu.
    y = max(y_l, y_r) + 16
    if y > H - 340:
        print(f"UYARI: icerik tasti ({y} > {H - 340}), gorseller kucultulmeli")
    y = p.tips(y)
    p.footer(y)

    os.makedirs(out_dir, exist_ok=True)
    png = os.path.join(out_dir, "VOLA_Kullanma_Kilavuzu_A3.png")
    pdf = os.path.join(out_dir, "VOLA_Kullanma_Kilavuzu_A3.pdf")
    p.canvas.save(png, dpi=(DPI, DPI))
    p.canvas.save(pdf, "PDF", resolution=DPI)
    print("poster:", png)
    print("poster:", pdf)
    return png, pdf


if __name__ == "__main__":
    build(sys.argv[1], sys.argv[2])
