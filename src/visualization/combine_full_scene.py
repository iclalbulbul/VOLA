"""
Otonom tümör tahminini (orijinal BT çözünürlüğüne geri hizalanmış hâliyle)
TotalSegmentator'ın ürettiği lob/hava yolu/damar yapılarıyla TEK bir
sahnede, doğru koordinatlarla birleştirir.
"""

import os
import nibabel as nib
import numpy as np

from src.inference.predict_and_visualize import predict_full_resolution
from src.visualization.mesh_export import export_all_structures


def _tumor_maskesini_temizle(tumor_mask, lob_birlesimi, min_bilesen: int = 20):
    """Tümör tahminini akciğer dışı ve gürültü bileşenlerinden arındırır.

    NEDEN BURADA: Karar eşiği argmax'tan (p>0,50) 0,05'e indirildi; bu, eksik
    segmentasyonu belirgin biçimde düzeltiyor ama yanlış pozitif sayısını da
    artırıyor. Gerçek bir hastada ölçüldü:

        eşik 0,50 ->    692 voksel,  3 bileşen,  0 tanesi <20 voksel
        eşik 0,05 -> 12.418 voksel, 31 bileşen, 20 tanesi <20 voksel

    Kodda zaten bir temizleme fonksiyonu vardı (predict_and_visualize.
    postprocess_tumor_mask) ama yalnızca komut satırı yolunda çağrılıyordu;
    uygulamanın 3B sahne yolu onu hiç kullanmıyordu, yani bu çöp doğrudan
    sahneye giriyordu.

    Akciğer maskesi olarak kaba HU eşiği yerine TotalSegmentator'ın lob
    maskeleri kullanılıyor -- burada zaten yüklü ve çok daha doğru. Tümör
    plevraya dayanabildiği için birleşim hafifçe genişletilir.
    """
    from scipy import ndimage

    if lob_birlesimi is None:
        return tumor_mask

    temiz = tumor_mask.copy()
    once = int((temiz == 1).sum())

    akciger = ndimage.binary_dilation(lob_birlesimi, iterations=3)
    temiz[~akciger] = 0
    disarida = once - int((temiz == 1).sum())

    etiket, n = ndimage.label(temiz == 1)
    atilan = 0
    if n:
        boy = ndimage.sum(temiz == 1, etiket, range(1, n + 1))
        for i, b in enumerate(boy):
            if b < min_bilesen:
                temiz[etiket == (i + 1)] = 0
                atilan += 1

    sonra = int((temiz == 1).sum())
    print(f"Tümör temizlendi: {once:,} -> {sonra:,} voksel "
          f"(akciğer dışı {disarida:,}; {atilan} küçük bileşen atıldı)")
    return temiz


def _tumor_olcumunu_yaz(mesh_output_dir: str, tumor_mask, spacing):
    """Tumor hacmini VOKSELDEN olcup mesh klasorune yazar.

    measurements.py bunu okur. Mesh'ten hesaplanan hacim yalnizca KAPALI
    yuzeyde dogrudur; kucuk lezyonlarda marching cubes kapali yuzey
    uretemiyor ve trimesh 0 donuyor.
    """
    import json

    voksel_mm3 = float(np.prod(spacing))
    sayi = int((tumor_mask == 1).sum())
    os.makedirs(mesh_output_dir, exist_ok=True)
    with open(os.path.join(mesh_output_dir, "tumor_olcum.json"), "w",
              encoding="utf8") as f:
        json.dump({"voksel": sayi, "voksel_mm3": voksel_mm3,
                   "hacim_mm3": sayi * voksel_mm3}, f, ensure_ascii=False)
    print(f"Tümör hacmi (voksel): {sayi:,} voksel = "
          f"{sayi * voksel_mm3 / 1000:.2f} cm³")


def build_combined_scene(cfg, image_path, totalseg_output_dir, mesh_output_dir, device, model=None):
    tumor_mask, spacing, model = predict_full_resolution(cfg, image_path, device, model)

    totalseg_files = {
        "lung_upper_lobe_left": "lung_upper_lobe_left.nii.gz",
        "lung_lower_lobe_left": "lung_lower_lobe_left.nii.gz",
        "lung_upper_lobe_right": "lung_upper_lobe_right.nii.gz",
        "lung_middle_lobe_right": "lung_middle_lobe_right.nii.gz",
        "lung_lower_lobe_right": "lung_lower_lobe_right.nii.gz",
        "airway": "lung_airways.nii.gz",
        "artery": "lung_arteries.nii.gz",
        "vein": "lung_veins.nii.gz",
    }
    colors = {
        "lung_upper_lobe_left": [0.85, 0.22, 0.18], "lung_lower_lobe_left": [0.62, 0.28, 0.82],
        "lung_upper_lobe_right": [0.26, 0.72, 0.36], "lung_middle_lobe_right": [0.88, 0.56, 0.14],
        "lung_lower_lobe_right": [0.22, 0.52, 0.82],
        "airway": [1.0, 1.0, 1.0], "artery": [0.16, 0.38, 0.90], "vein": [0.86, 0.11, 0.14],
        "tumor": [1.0, 0.0, 0.0],
    }
    # Saydamlik varsayilanlari OLCUMLE ayarlandi.
    #
    # Damarlar once %70'ti ve sahne okunamiyordu. Once geometriden suphelendik:
    # "Taubin yumusatma damarlari sisiriyor olabilir". Olculdu, tersi cikti --
    # yumusatma hacmi %14 KUCULTUYOR (arter 249,5 -> 214,4 cm3). Maske de
    # anatomiye uygun: yaricap medyani 1,46 mm, maksimum 15,03 mm (ana
    # pulmoner arter). Yani damarlar kalin degil, BASKIN: arter + ven birlikte
    # ~500 cm3 ve %70 opakken neredeyse gorunmez lobun icinde kati duruyorlar.
    #
    # Cozum maskeyi asindirmak DEGIL (bu veriyi bozardi), saydamligi
    # dusurmek. Ven ayrica varsayilan olarak kapali baslar: iki agac ust uste
    # gorsel gurultunun yarisini olusturuyor, kullanici panelden acabilir.
    opacities = {k: (0.28 if "lobe" in k else 0.35) for k in colors}
    # Hava yolu neredeyse opak: bronkopulmoner segmentler onun dallanmasindan
    # turetildigi icin sahnedeki ANA REFERANS yapi. Kullanici "gozukmesi
    # onemli" dedi; saydam birakildiginda segmentlerin icinde kayboluyordu.
    opacities["airway"] = 0.95
    opacities["tumor"] = 1.0

    # Varsayilan olarak gizli baslayan yapilar (kullanici panelden acabilir).
    gizli = {"vein"}

    combined, ref_shape, structures_cfg = None, None, {}
    lob_birlesimi = None

    # Maskeler önce TOPLUCA okunur: damar rafinesi lob birleşimine ihtiyaç
    # duyduğu için tek geçişte yapılamıyor.
    maskeler, ref_shape = {}, None
    for name, fname in totalseg_files.items():
        m = nib.load(os.path.join(totalseg_output_dir, fname)).get_fdata().astype(bool)
        if ref_shape is None:
            ref_shape = m.shape
        if m.shape != ref_shape:
            print(f"[UYARI] {name} boyutu uyuşmuyor ({m.shape} != {ref_shape}), atlanıyor.")
            continue
        maskeler[name] = m
        if "lobe" in name:
            lob_birlesimi = m if lob_birlesimi is None else (lob_birlesimi | m)

    # --- Damar maskelerini GÖRÜNTÜYE oturt --------------------------------
    # TotalSegmentator'ın damar maskesi gerçek damarın dışına taşıyor.
    # Ölçüldü: maskenin en dıştaki 1-2 mm'lik kabuğu parankim yoğunluğunda
    # (sınır içi medyan -526 HU, damar sayılan oran %6,8). Göğüs cerrahisi
    # danışmanımızın "damarlar anatomik olarak bu kadar kalın değil"
    # gözlemi bundan kaynaklanıyordu.
    #
    # Eşik hastadan ÖLÇÜLÜR (lümen ile parankimin orta noktası), sabit
    # yazılmaz: kontrastsız çekimde lümen ~+40 HU olur ve eşik kayar.
    # Hava yoluna UYGULANMAZ -- orada lümen havadır, mantık ters çalışır.
    if lob_birlesimi is not None:
        try:
            from src.analysis.damar_rafine import rafine_et

            ct_hu = nib.load(image_path).get_fdata().astype(np.float32)
            zoom = nib.load(image_path).header.get_zooms()[:3]
            if ct_hu.shape == ref_shape:
                for damar_ad in ("artery", "vein"):
                    if damar_ad not in maskeler:
                        continue
                    yeni, bilgi = rafine_et(ct_hu, maskeler[damar_ad],
                                            lob_birlesimi, zoom)
                    maskeler[damar_ad] = yeni
                    print(f"{damar_ad} görüntüye oturtuldu: "
                          f"{bilgi['once_cm3']:.0f} -> {bilgi['sonra_cm3']:.0f} cm³ "
                          f"(-%{bilgi['azalma']*100:.0f}; eşik {bilgi['esik_hu']:.0f} HU, "
                          f"lümen {bilgi['lumen_hu']:+.0f}, parankim {bilgi['parankim_hu']:.0f})")
            else:
                print(f"[UYARI] BT boyutu maskeyle uyuşmuyor, damar rafinesi atlandı.")
        except Exception as hata:
            print(f"[UYARI] Damar rafinesi yapılamadı: {hata}")

    for i, name in enumerate(totalseg_files, start=1):
        mask = maskeler.get(name)
        if mask is None:
            continue
        if combined is None:
            combined = np.zeros(ref_shape, dtype=np.uint8)
        combined[mask] = i
        # lob_birlesimi yukarıda, rafineden ÖNCE kuruldu -- burada tekrar
        # kurulmaz, yoksa rafine edilmiş damarlarla karışırdı.
        structures_cfg[name] = {"label_value": i, "color": colors[name],
                                "opacity": opacities[name],
                                "visible": name not in gizli}

    tumor_label = len(totalseg_files) + 1
    print(f"Tümör maskesi boyutu: {tumor_mask.shape}, referans boyut: {ref_shape}")
    if tumor_mask.shape == ref_shape:
        tumor_mask = _tumor_maskesini_temizle(tumor_mask, lob_birlesimi)
        combined[tumor_mask == 1] = tumor_label

        # Hacmi VOKSELDEN yaz. measurements.py bunu okuyacak; mesh'ten
        # hesaplanan hacim kapali olmayan yuzeylerde 0 donuyordu (gercek bir
        # hastada rapor "Hacim 0,00 cm3 / cap 7,3 mm" yazdi).
        _tumor_olcumunu_yaz(mesh_output_dir, tumor_mask, spacing)
        structures_cfg["tumor"] = {"label_value": tumor_label, "color": colors["tumor"], "opacity": opacities["tumor"]}
        print("Tümör başarıyla sahneye hizalandı.")
    else:
        print("[UYARI] Boyut uyuşmazlığı -- tümör sahneye eklenemedi. Bu durumu birlikte inceleyelim.")

    # --- Bronkopulmoner segmentler ------------------------------------------
    # SAHNEDE LOB YOKTUR. Segmentler lobları TAM OLARAK böldüğü için ikisi
    # birlikte gösterildiğinde akciğerin hacmi iki kez kaplanıyordu: ışık
    # fazladan 18 yarı saydam kabuktan geçiyor, sahne sütlü bir pusa dönüşüyor
    # ve damar ağaçları kayboluyordu. Aynı GLB segmentler hariç tutularak
    # renderlendiğinde sahne tertemiz çıkıyor -- fark tamamen bu katmandan
    # geliyordu.
    #
    # Lob bilgisi kaybolmuyor: her segment kendi lobunun renk ailesinden
    # boyanıyor ve Yapılar panelinde lobuna göre gruplanıyor. Lob maskeleri
    # ayrıca lob hacim denetiminde ve tümör konum ölçümünde kullanılmaya
    # devam ediyor -- oralar görselleştirmeden bağımsız.
    segment_cfg = {}
    if cfg.get("visualization", {}).get("bronkopulmoner_segmentler", True):
        try:
            segment_cfg = _segmentleri_ekle(
                totalseg_output_dir, mesh_output_dir, spacing, ref_shape
            )
        except Exception as hata:
            # Segment çıkarımı sahnenin geri kalanını asla engellememeli:
            # damarlar ve tümör zaten hazır, loblar da yedek olarak kalır.
            print(f"[UYARI] Bronkopulmoner segmentler eklenemedi: {hata}")

    if segment_cfg:
        # Segmentler üretildi: loblar sahneden çıkarılır, mesh'leri de
        # üretilmez (beşi birden yarım milyon üçgenlik dosyalar).
        atilan = [ad for ad in structures_cfg if "lobe" in ad]
        for ad in atilan:
            structures_cfg.pop(ad)
        print(f"  {len(atilan)} lob sahneden çıkarıldı; akciğeri "
              f"{len(segment_cfg)} segment temsil ediyor.")
    else:
        print("[UYARI] Segment üretilemedi -- akciğer loblarla gösterilecek.")

    export_all_structures(combined, spacing, structures_cfg, mesh_output_dir)
    structures_cfg.update(segment_cfg)

    return structures_cfg, model


# Segment renkleri: her lob kendi ton ailesinden, lob renkleriyle uyumlu.
# Aynı lobun segmentleri birbirinden ayırt edilebilsin diye parlaklık kaydırılır.
SEGMENT_TON = {
    "lung_upper_lobe_right": [0.26, 0.72, 0.36],
    "lung_middle_lobe_right": [0.88, 0.56, 0.14],
    "lung_lower_lobe_right": [0.22, 0.52, 0.82],
    "lung_upper_lobe_left": [0.85, 0.22, 0.18],
    "lung_lower_lobe_left": [0.62, 0.28, 0.82],
}


def _segment_rengi(lob: str, sira: int, toplam: int):
    """Lobun ton ailesinden canlı ve birbirinden ayırt edilebilir renk üretir.

    İKİ KEZ YANLIŞ YAPILDI, İKİSİ DE ÖLÇÜLDÜ:

    1. İlk sürüm parlaklığı -0,25...+0,25 kaydırıyordu. Her lobun ilk
       segmentleri ana tondan KOYU çıkıyor, siyah zeminde %28 saydamlıkla
       neredeyse görünmüyordu -- akciğer "ışık almamış" gibi duruyordu.
    2. İkinci sürüm bunu düzeltmek için TÜM KANALLARI yukarı çekti. Parlaklık
       düzeldi ama renkler beyaza doğru kayıp DOYGUNLUĞUNU kaybetti: soluk
       pastel tonlar, "cansız" görünüm.

    Doğrusu RGB'de değil HSV'de çalışmak: ton (hue) ve doygunluk (saturation)
    korunur, yalnızca parlaklık (value) değişir. Böylece hem her segment
    okunur parlaklıkta olur hem renk canlı kalır. Ayırt edilebilirlik için
    ton da küçük bir aralıkta kaydırılır -- lob kimliği bozulmayacak kadar.
    """
    import colorsys

    taban = SEGMENT_TON.get(lob, [0.6, 0.6, 0.6])
    h, s, v = colorsys.rgb_to_hsv(*taban)

    oran = (sira / (toplam - 1)) if toplam > 1 else 0.5

    # Doygunluk yüksek tutulur: soluk pastel olmasın.
    s = max(0.62, min(0.95, s))
    # Parlaklık 0,62 ile 1,00 arasında: en koyusu bile siyah zeminde okunur.
    v = 0.62 + oran * 0.38
    # Ton kaydırması ±0,035: komşu segmentler ayrışır, lob ailesi korunur.
    h = (h + (oran - 0.5) * 0.07) % 1.0

    return [float(c) for c in colorsys.hsv_to_rgb(h, s, v)]


def _segmentleri_ekle(totalseg_output_dir: str, mesh_output_dir: str,
                      spacing: tuple, ref_shape) -> dict:
    """Bronkopulmoner segmentleri çıkarıp sahneye ayrı yapılar olarak ekler.

    Segmentler lobları tam olarak böldüğü için ayrı bir etiket haritasından
    üretilirler; aynı dizide `combined` üzerine yazsalardı lobları silerlerdi.
    """
    from src.analysis.segments import segmentleri_cikar

    segment_dir = os.path.join(totalseg_output_dir, "segmentler")
    sonuc = segmentleri_cikar(totalseg_output_dir, segment_dir)
    if not sonuc["segmentler"]:
        print("[UYARI] Bronkopulmoner segment üretilemedi.")
        return {}

    etiket_yolu = os.path.join(segment_dir, "segmentler_etiket.nii.gz")
    etiket = nib.load(etiket_yolu).get_fdata().astype(np.int16)
    if etiket.shape != ref_shape:
        print(f"[UYARI] Segment etiket boyutu uyuşmuyor "
              f"({etiket.shape} != {ref_shape}), segmentler atlanıyor.")
        return {}

    lob_icinde = {}
    for kayit in sonuc["segmentler"]:
        lob_icinde.setdefault(kayit["lob"], []).append(kayit)

    segment_cfg = {}
    for lob, kayitlar in lob_icinde.items():
        taraf = "sol" if lob.endswith("_left") else "sag"
        for sira, kayit in enumerate(kayitlar):
            ad = f"segment_{taraf}_{kayit['etiket'].replace('+', '_')}"
            segment_cfg[ad] = {
                "label_value": kayit["kod"],
                "color": _segment_rengi(lob, sira, len(kayitlar)),
                # Segmentler artık akciğerin KENDİSİNİ temsil ediyor (loblar
                # sahneden çıkarıldı), bu yüzden eski lob saydamlığıyla aynı
                # değerde ve açık başlıyorlar. Önceki %18, loblarla üst üste
                # bindikleri dönemden kalmaydı.
                "opacity": 0.28,
                "visible": True,
            }

    # Segmentler ikincil yapı: seyreltilerek üretilir. 0,85 ölçümle seçildi --
    # tek segmentte 90.152 üçgen 13.522'ye iniyor (STL 60 MB -> ~9 MB) ve
    # yarı saydam arka plan yüzeyinde fark görünmüyor. Sahne GLB'si zaten
    # 73 MB; seyreltmeden eklemek görüntüleyiciyi gereksiz yere yorardı.
    export_all_structures(etiket, spacing, segment_cfg, mesh_output_dir, decimate=0.85)
    print(f"  {len(segment_cfg)} bronkopulmoner segment sahneye eklendi.")
    return segment_cfg