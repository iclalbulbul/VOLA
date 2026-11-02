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

YÖNTEM
------
Her lobun hacmi, toplam akciğer hacmine oranlanır ve sağlıklı yetişkin
ortalamasıyla karşılaştırılır. Rezeksiyon iki yönlü iz bırakır: çıkarılan lobun
etiketi beklenenden çok küçük kalır, komşu/karşı loblar telafi edici genişlemeyle
büyür. Oran kullanmak, kişiden kişiye değişen mutlak akciğer hacmini sadeleştirir.

Bu bir TANI DEĞİLDİR; yalnızca "bu lobun segmentasyonuna güvenme" uyarısıdır.
"""

from __future__ import annotations

import os

import nibabel as nib
import numpy as np

# Sağlıklı yetişkinde lobun toplam akciğer hacmine oranı (literatür ortalaması).
# Kişisel değişkenlik yüksektir; bu yüzden eşik geniş tutulmuştur.
BEKLENEN_ORAN = {
    "lung_upper_lobe_right": 0.200,
    "lung_middle_lobe_right": 0.085,
    "lung_lower_lobe_right": 0.245,
    "lung_upper_lobe_left": 0.235,
    "lung_lower_lobe_left": 0.235,
}

LOB_ADI = {
    "lung_upper_lobe_right": "Sağ üst lob",
    "lung_middle_lobe_right": "Sağ orta lob",
    "lung_lower_lobe_right": "Sağ alt lob",
    "lung_upper_lobe_left": "Sol üst lob",
    "lung_lower_lobe_left": "Sol alt lob",
}

# Beklenen orandan bu kadar sapma şüpheli sayılır. %40, sağlıklı bireylerdeki
# doğal değişkenliğin (yaklaşık ±%25) üstünde kalacak şekilde seçildi.
SAPMA_ESIGI = 0.40

# Tek taraf toplamın bu kadarından azını kaplıyorsa o tarafta hacim kaybı vardır.
# Normal dağılım sağ %53 / sol %47'dir.
TARAF_ESIGI = 0.40


def _maske_hacmi(seg_dir: str, ad: str, voksel_cm3: float):
    yol = os.path.join(seg_dir, ad + ".nii.gz")
    if not os.path.exists(yol):
        return None
    veri = nib.load(yol).get_fdata(dtype=np.float32) > 0.5
    return float(veri.sum()) * voksel_cm3


def denetle(ct_yolu: str, seg_dir: str) -> dict:
    """Lob hacimlerini ölçer ve makul olmayanları işaretler.

    Döndürülen sözlük:
        loblar   : her lob için hacim, ölçülen oran, beklenen oran, sapma, şüpheli
        uyarilar : kullanıcıya gösterilecek metinler (boşsa sorun yok)
        taraf    : sol/sağ hacim dağılımı
    """
    ct = nib.load(ct_yolu)
    zx, zy, zz = (float(z) for z in ct.header.get_zooms())
    voksel_cm3 = zx * zy * zz / 1000.0

    hacimler = {}
    for ad in BEKLENEN_ORAN:
        h = _maske_hacmi(seg_dir, ad, voksel_cm3)
        if h is not None:
            hacimler[ad] = h

    toplam = sum(hacimler.values())
    if toplam <= 0:
        return {"loblar": [], "uyarilar": [], "taraf": None}

    loblar, uyarilar = [], []
    for ad, hacim in hacimler.items():
        oran = hacim / toplam
        beklenen = BEKLENEN_ORAN[ad]
        sapma = (oran - beklenen) / beklenen
        supheli = abs(sapma) > SAPMA_ESIGI
        loblar.append({
            "ad": ad,
            "etiket": LOB_ADI[ad],
            "hacim_cm3": hacim,
            "oran": oran,
            "beklenen_oran": beklenen,
            "sapma": sapma,
            "supheli": supheli,
        })
        if supheli:
            yon = "küçük" if sapma < 0 else "büyük"
            uyarilar.append(
                f"{LOB_ADI[ad]}: beklenenden %{abs(sapma) * 100:.0f} {yon} "
                f"({hacim:.0f} cm³, toplamın %{oran * 100:.1f}'i; "
                f"beklenen %{beklenen * 100:.1f})"
            )

    sol = sum(h for a, h in hacimler.items() if a.endswith("_left"))
    sag = toplam - sol
    taraf = {"sol_cm3": sol, "sag_cm3": sag,
             "sol_oran": sol / toplam, "sag_oran": sag / toplam}

    for etiket, oran in (("Sol", taraf["sol_oran"]), ("Sağ", taraf["sag_oran"])):
        if oran < TARAF_ESIGI:
            uyarilar.append(
                f"{etiket} akciğer toplam hacmin yalnızca %{oran * 100:.0f}'ini "
                f"kaplıyor (normal %47/%53). Bu tarafta hacim kaybı var."
            )

    if uyarilar:
        uyarilar.append(
            "Rezeksiyon (lobektomi/segmentektomi) geçirmiş akciğerde lob "
            "segmentasyonu güvenilir değildir: model çıkarılmış lobu, komşu "
            "lobun genişlemiş dokusunu etiketleyerek VAR GİBİ gösterir. "
            "Sahnedeki lob sınırlarını tanısal amaçla kullanmayın."
        )

    return {"loblar": sorted(loblar, key=lambda x: x["sapma"]),
            "uyarilar": uyarilar, "taraf": taraf}


def ozet_metni(sonuc: dict) -> str:
    """Denetim sonucunu rapora ve arayüze uygun düz metne çevirir."""
    if not sonuc.get("loblar"):
        return "Lob denetimi yapılamadı (segmentasyon bulunamadı)."
    if not sonuc["uyarilar"]:
        return "Lob hacimleri beklenen aralıkta; belirgin bir tutarsızlık yok."
    return "\n".join("• " + u for u in sonuc["uyarilar"])
