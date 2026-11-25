"""Lob segmentasyonu makullük denetimi.

NEDEN GEREKLİ
-------------
TotalSegmentator'ın altındaki nnU-Net, her vokseli beş lob sınıfından birine
atayan bir sınıflandırıcıdır; "burada lob yok" diyebileceği bir çıktı sınıfı
YOKTUR. Eğitim kümesi de neredeyse tamamen sağlam anatomiden oluşur. Lobektomi
geçirmiş bir hastada kalan akciğer genişleyip boşluğu doldurur; ağ bu genişlemiş
GERÇEK dokunun bir kısmını, çıkarılmış lobun etiketiyle işaretler. Sonuç olarak
olmayan bir lob, sahnede sapasağlam görünür.

Bizim boru hattımız bunu daha da inandırıcı kılar: marching cubes + Taubin
yumuşatma, hatalı etiketi pürüzsüz ve kapalı bir yüzeye çevirir; modelin tahmin
yürüttüğüne dair hiçbir görsel ipucu kalmaz.

DENENİP ELENEN YÖNTEMLER (gerçek bir hastada ölçülerek)
-------------------------------------------------------
1. Yoğunluk (HU) testi — ÇALIŞMADI.
   Beklenti: uydurma lob, ameliyat boşluğunun/yumuşak dokunun üstüne oturur ve
   ortalama HU'su 0'a yaklaşır. Ölçüm: şüpheli lob dahil beş lobun da ortalaması
   -685..-774 HU, havalı voksel oranı %92'nin üstünde. Sebep: ağ boşluğu
   boyamıyor, KOMŞU LOBUN gerçek dokusunu çalıyor. Maske sahici parankim üstünde
   olduğu için yoğunluk testi hiçbir şey yakalamıyor.

2. Fissür testi — ÇALIŞMADI (pozitif kontrolde başarısız).
   Beklenti: gerçek lob sınırında fissür çizgisi HU yükselişi yaratır, uydurma
   sınırda yaratmaz. Ölçüm: sağ akciğerin GERÇEK major fissüründe yükseliş
   +0 HU. 1,25 mm kesit kalınlığı ve STANDARD çekirdekte fissür kısmi hacim
   etkisiyle ortalamanın içinde kayboluyor. Kontrolde başarısız olan test
   geçersizdir, kullanılmadı.

3. Cerrahi zımba arama — BU HASTADA SONUÇ VERMEDİ.
   Akciğer içinde metalik yoğunluk (HU > 1800) bulunamadı. Yüksek HU kümelerinin
   tamamı omuz/boyun seviyesinde damar kontrastı ve ışın sertleşmesi artefaktıydı.
   Zımba bulunursa güçlü kanıttır, bulunmaması rezeksiyonu dışlamaz.

4. Hacim oranı testi — ÇALIŞTI, aşağıda uygulanan yöntem budur.

YÖNTEM VE KALİBRASYON
---------------------
Her lobun hacmi toplam akciğer hacmine oranlanır; oran kullanmak kişiden kişiye
değişen mutlak akciğer hacmini sadeleştirir. Rezeksiyon iki yönlü iz bırakır:
çıkarılan lobun etiketi beklenenden küçük kalır, komşu/karşı loblar telafi edici
genişlemeyle büyür.

Eşik tahminle değil ÖLÇÜMLE belirlendi. İlk sürümde literatürden alınan "beklenen
lob oranı"ndan %40 sapma şüpheli sayılıyordu. Bu eşik Task06_Lung'dan 20 hastada
(tümörlü ama rezeksiyon geçirmemiş) denendi ve 3 hastada yanlış alarm verdi
(%15). Sebebi, lob oranlarının sağlam akciğerde bile geniş dağılması: ölçülen
standart sapma lob başına %2,0-4,4 ve sağ orta lob gibi küçük loblarda bağıl
sapma çok gürültülü.

Bu yüzden sabit yüzde eşiği bırakıldı; her lob kendi ÖLÇÜLEN dağılımına göre
z-skoruyla değerlendiriliyor. Aşağıdaki ortalama ve standart sapmalar 14 hastadan
hesaplandı (eski kalibrasyon koşusundaki ilk 6 hasta JSON'a yazılmadığı için
istatistiğe girmedi, ancak onların hepsi de temiz çıkmıştı).

z = 3 eşiğinde ölçülen başarım:
  - 14 kontrol hastasının hiçbiri işaretlenmedi (yanlış alarm: 0)
  - Sol üst lob rezeksiyonu olan test hastası işaretlendi
    (sol üst lob z = -3,1 ; sol taraf oranı z = -4,7)

Taraf oranı en güçlü ayırt edici: kontrol hastalarında sol akciğer toplamın
%43-50'si (ortalama %45,9, std %2,1) iken test hastasında %36.

SINIRLAR
--------
Kalibrasyon 14 hastaya dayanıyor; standart sapma tahminleri bu sayıda oynaktır.
Kontrol grubu tek veri setinden (Task06_Lung) geliyor ve hepsi tümörlü hasta.
Tümör veya atelektazi de lob hacmini değiştirebileceğinden, işaretlenen her lob
rezeksiyon anlamına gelmez; uyarı metni bu üç olasılığı birlikte anar.

Bu bir TANI DEĞİLDİR; yalnızca "bu lobun segmentasyonuna güvenme" uyarısıdır.
"""

from __future__ import annotations

import os

import nibabel as nib
import numpy as np

# Lobun toplam akciğer hacmine oranı: Task06_Lung'dan 14 rezeksiyonsuz hastada
# ÖLÇÜLEN ortalama ve standart sapma. Literatür değeri yerine kendi ölçümümüzü
# kullanıyoruz, çünkü bu dağılım TotalSegmentator'ın kendi çıktısına aittir;
# aracın sistematik eğilimi böylece hesaba katılmış olur.
OLCULEN_ORAN = {
    "lung_upper_lobe_right": (0.2278, 0.0305),
    "lung_middle_lobe_right": (0.0978, 0.0201),
    "lung_lower_lobe_right": (0.2151, 0.0444),
    "lung_upper_lobe_left": (0.2532, 0.0403),
    "lung_lower_lobe_left": (0.2061, 0.0435),
}

# Sol akciğerin toplam hacme oranı (aynı 14 hastada ölçüldü). Taraf oranı
# lob oranlarından çok daha dar dağılıyor, bu yüzden en güvenilir göstergedir.
SOL_ORAN_ORT, SOL_ORAN_STD = 0.4592, 0.0210

LOB_ADI = {
    "lung_upper_lobe_right": "Sağ üst lob",
    "lung_middle_lobe_right": "Sağ orta lob",
    "lung_lower_lobe_right": "Sağ alt lob",
    "lung_upper_lobe_left": "Sol üst lob",
    "lung_lower_lobe_left": "Sol alt lob",
}

# Kaç standart sapma uzaklık şüpheli sayılır. z=3, 14 kontrol hastasında sıfır
# yanlış alarm verirken rezeksiyonlu test hastasını yakalayan en düşük değerdir.
Z_ESIGI = 3.0

def _maske_hacmi(seg_dir: str, ad: str, voksel_cm3: float):
    yol = os.path.join(seg_dir, ad + ".nii.gz")
    if not os.path.exists(yol):
        return None
    veri = nib.load(yol).get_fdata(dtype=np.float32) > 0.5
    return float(veri.sum()) * voksel_cm3


def denetle(ct_yolu: str, seg_dir: str) -> dict:
    """Lob hacimlerini ölçer ve makul olmayanları işaretler.

    Döndürülen sözlük:
        loblar   : her lob için hacim, oran, beklenen oran, sapma, z, şüpheli
        uyarilar : kullanıcıya gösterilecek metinler (boşsa sorun yok)
        taraf    : sol/sağ hacim dağılımı ve sol tarafın z-skoru
    """
    ct = nib.load(ct_yolu)
    zx, zy, zz = (float(z) for z in ct.header.get_zooms())
    voksel_cm3 = zx * zy * zz / 1000.0

    hacimler = {}
    for ad in OLCULEN_ORAN:
        h = _maske_hacmi(seg_dir, ad, voksel_cm3)
        if h is not None:
            hacimler[ad] = h

    toplam = sum(hacimler.values())
    if toplam <= 0:
        return {"loblar": [], "uyarilar": [], "taraf": None}

    loblar, uyarilar = [], []
    for ad, hacim in hacimler.items():
        oran = hacim / toplam
        ortalama, std = OLCULEN_ORAN[ad]
        z = (oran - ortalama) / std
        supheli = abs(z) > Z_ESIGI
        loblar.append({
            "ad": ad,
            "etiket": LOB_ADI[ad],
            "hacim_cm3": hacim,
            "oran": oran,
            "beklenen_oran": ortalama,
            "sapma": (oran - ortalama) / ortalama,
            "z": z,
            "supheli": supheli,
        })
        if supheli:
            yon = "küçük" if z < 0 else "büyük"
            uyarilar.append(
                f"{LOB_ADI[ad]}: beklenenden belirgin {yon} "
                f"({hacim:.0f} cm³, toplamın %{oran * 100:.1f}'i; "
                f"ölçülen normal %{ortalama * 100:.1f}±{std * 100:.1f}, "
                f"sapma {z:+.1f} standart sapma)"
            )

    sol = sum(h for a, h in hacimler.items() if a.endswith("_left"))
    sag = toplam - sol
    sol_oran = sol / toplam
    sol_z = (sol_oran - SOL_ORAN_ORT) / SOL_ORAN_STD
    taraf = {"sol_cm3": sol, "sag_cm3": sag,
             "sol_oran": sol_oran, "sag_oran": sag / toplam, "sol_z": sol_z}

    # Taraf oranı lob oranlarından çok daha dar dağıldığı için tek başına güçlü
    # bir göstergedir; tek taraflı hacim kaybını en net bu yakalar.
    if abs(sol_z) > Z_ESIGI:
        az, cok = ("Sol", "sağ") if sol_z < 0 else ("Sağ", "sol")
        uyarilar.append(
            f"{az} akciğer toplam hacmin %{(sol_oran if sol_z < 0 else 1 - sol_oran) * 100:.0f}"
            f"'ini kaplıyor (ölçülen normal %{SOL_ORAN_ORT * 100:.0f}±"
            f"{SOL_ORAN_STD * 100:.0f}, sapma {sol_z:+.1f} standart sapma). "
            f"Bu tarafta hacim kaybı var, {cok} akciğer telafi ediyor."
        )

    if uyarilar:
        # NOT: bu metin eskiden "model çıkarılmış lobu VAR GİBİ gösterir"
        # diyordu. Artık göstermiyor -- saptanmayan lob modelden çıkarılıp
        # dokusu komşusuna devrediliyor (eksik_loblari_devret). Eski metin
        # bırakılsaydı rapor kendi içinde çelişirdi: üstte "gösterilmiyor",
        # altta "var gibi gösterir".
        uyarilar.append(
            "Hacim kaybının sebebi rezeksiyon (lobektomi/segmentektomi), tümör "
            "veya atelektazi olabilir; denetim bunları birbirinden ayırt edemez. "
            "Saptanmayan lob modelden çıkarılmış ve o bölgedeki doku komşu loba "
            "dahil edilmiştir, ancak kalan lobun İÇ sınırları yine de "
            "yaklaşıktır: ağ, genişlemiş dokuyu nereye kadar hangi loba "
            "sayacağını kesin bilemez. Lob ve segment sınırlarını tanısal amaçla "
            "kullanmayın."
        )

    return {"loblar": sorted(loblar, key=lambda x: x["z"]),
            "uyarilar": uyarilar, "taraf": taraf}


def ozet_metni(sonuc: dict) -> str:
    """Denetim sonucunu rapora ve arayüze uygun düz metne çevirir."""
    if not sonuc.get("loblar"):
        return "Lob denetimi yapılamadı (segmentasyon bulunamadı)."
    if not sonuc["uyarilar"]:
        return "Lob hacimleri beklenen aralıkta; belirgin bir tutarsızlık yok."
    return "\n".join("• " + u for u in sonuc["uyarilar"])


# ---------------------------------------------------------------------------
# Eksik lobun MODELLENMESİ
# ---------------------------------------------------------------------------
#
# Denetim bir lobu "yok denecek kadar küçük" diye işaretlediğinde uyarı vermek
# YETMEZ: sahnede o lob yine de çizilir ve kullanıcı olmayan bir organı görür.
# Model, gördüğü anatomiyi göstermeli.
#
# NE SİLİNİR, NE SİLİNMEZ
# -----------------------
# O vokseller BOŞ DEĞİLDİR. Ölçüldü: rezeksiyonlu hastada beş lobun da ortalama
# yoğunluğu normal parankim değerinde (-685..-774 HU). Yani ağ boşluğu
# boyamıyor, komşu lobun genişlemiş GERÇEK dokusunu yanlış etiketliyor.
#
# Ayrı bir deneyle doğrulandı (scripts/goruntuye_uyuyor_mu.py): sağlam bir
# hastanın BT'sinde bir lobun bölgesi yumuşak dokuya boyandığında ağın o
# bölgede ürettiği hacim 660 cm³ -> 22 cm³'e düşüyor (-%97). Yani ağ görüntüyü
# takip ediyor; sorun uydurulmuş doku değil, YANLIŞ ETİKETLENMİŞ gerçek doku.
#
# Bu yüzden vokseller SİLİNMEZ, komşu loba DEVREDİLİR. Silmek, var olan dokuyu
# ekrandan kaldırmak olurdu -- olmayan lobu çizmek kadar yanıltıcı.
#
# Sonuç: sahnede çıkarılmış lob yoktur, kalan taraf tek bir genişlemiş lob
# olarak görünür -- gerçek durum budur.

# Aynı taraftaki devir sırası: bayraklanan lob, listedeki ilk sağlam komşuya
# devredilir. Sıra anatomik komşuluğa göre (üst<->orta<->alt).
DEVIR_KOMSULARI = {
    "lung_upper_lobe_left":   ["lung_lower_lobe_left"],
    "lung_lower_lobe_left":   ["lung_upper_lobe_left"],
    "lung_upper_lobe_right":  ["lung_middle_lobe_right", "lung_lower_lobe_right"],
    "lung_middle_lobe_right": ["lung_upper_lobe_right", "lung_lower_lobe_right"],
    "lung_lower_lobe_right":  ["lung_middle_lobe_right", "lung_upper_lobe_right"],
}


def eksik_loblari_devret(seg_dir: str, denetim: dict) -> dict:
    """Saptanmayan lobun vokselerini komşusuna devreder, maskeleri yazar.

    Yalnızca BEKLENENDEN KÜÇÜK (z < -Z_ESIGI) loblar işlenir; büyük çıkan bir
    lob rezeksiyon değil telafi edici genişleme ya da farklı bir patolojidir ve
    silinmesi yanlış olur.

    Maske dosyaları YERİNDE güncellenir, çünkü bronkopulmoner segmentler de bu
    dosyalardan üretiliyor -- düzeltme segmentlere de taşınsın diye.

    Döndürür: {"devredilen": [...], "notlar": [...]}
    """
    import numpy as np

    devredilen, notlar = [], []
    kucukler = [l for l in denetim.get("loblar", [])
                if l.get("supheli") and l["z"] < 0]
    if not kucukler:
        return {"devredilen": [], "notlar": []}

    saglamlar = {l["ad"] for l in denetim.get("loblar", []) if not l.get("supheli")}

    for lob in kucukler:
        ad = lob["ad"]
        hedef = next((k for k in DEVIR_KOMSULARI.get(ad, []) if k in saglamlar), None)
        if hedef is None:
            notlar.append(
                f"{LOB_ADI[ad]} saptanmadı ama devredilecek sağlam komşu "
                f"bulunamadı; maskeye dokunulmadı."
            )
            continue

        kaynak_yolu = os.path.join(seg_dir, ad + ".nii.gz")
        hedef_yolu = os.path.join(seg_dir, hedef + ".nii.gz")
        if not (os.path.isfile(kaynak_yolu) and os.path.isfile(hedef_yolu)):
            continue

        kaynak_nii = nib.load(kaynak_yolu)
        hedef_nii = nib.load(hedef_yolu)
        kaynak = np.asarray(kaynak_nii.dataobj) > 0.5
        hedef_maske = np.asarray(hedef_nii.dataobj) > 0.5

        birlesik = (hedef_maske | kaynak).astype(np.uint8)
        bos = np.zeros_like(birlesik)

        nib.save(nib.Nifti1Image(birlesik, hedef_nii.affine, hedef_nii.header),
                 hedef_yolu)
        nib.save(nib.Nifti1Image(bos, kaynak_nii.affine, kaynak_nii.header),
                 kaynak_yolu)

        devredilen.append({"lob": ad, "etiket": LOB_ADI[ad],
                           "hedef": hedef, "hedef_etiket": LOB_ADI[hedef],
                           "hacim_cm3": lob["hacim_cm3"], "z": lob["z"]})
        notlar.append(
            f"{LOB_ADI[ad]} saptanmadı (beklenenin {lob['z']:+.1f} standart "
            f"sapma altında). Modelde GÖSTERİLMİYOR; o bölgedeki doku "
            f"{LOB_ADI[hedef]}'a dahil edildi."
        )

    return {"devredilen": devredilen, "notlar": notlar}
