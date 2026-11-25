"""Damar maskelerini BT görüntüsüne oturtur.

SORUN
-----
Göğüs cerrahisi danışmanımız damarların anatomik olarak bu kadar kalın
olmadığını söyledi. Ölçtük ve haklı çıktı.

İlk iki ölçüm yanıltıcıydı ve bunu kayda geçirmek önemli:

  1. "Maske içindeki mesafe dönüşümünün medyanı 1,46 mm, makul." YANLIŞ
     SORU: mesafe dönüşümü maskenin içindeki her voksel için hesaplanır ve
     kalın damarlar çok daha fazla voksel içerdiği için dağılımı kendilerine
     çeker.
  2. "Merkez hattı çapı 3,0 mm, subsegmental aralıkta, makul." YİNE YANLIŞ
     SORU: bu ölçüm maskenin kendisini doğru varsayıyor; maskenin GÖRÜNTÜYLE
     uyuşup uyuşmadığını sormuyor.

Doğru soru şu: maskenin sınırı görüntüde nereye oturuyor? Kontrastlı BT'de
damar lümeni parlak, parankim koyu. Sınırdan içeri doğru HU profili
çıkarıldığında (gerçek hastada ölçüldü):

    +3 mm ve içi          HU   91    %99,8 damar yoğunluğunda
    +2..3 mm              HU   72    %95,9
    +1..2 mm              HU -148    %42,9
    0..+1 mm (sınır içi)  HU -526    %6,8     <-- PARANKİM

Yani maskenin en dıştaki 1-2 mm'lik kabuğu damar değil. Toplamda maske
hacminin yalnızca %26'sı damar yoğunluğunda.

YÖNTEM
------
Maske içinde kalıp HU eşiğinin altında olan vokseller atılır. Bu veriyi
bozmak değil; segmentasyonun KULLANMADIĞI görüntü kanıtını uygulamak.

Eşik sabit yazılmaz, her hastada ÖLÇÜLÜR: kısmi hacim etkisinde bir voksel,
değeri lümen ile parankimin tam ortasındaysa yarı yarıya damardır -- gerçek
damar yüzeyi oradadır. Lümen değeri maskenin derinindeki (>=2 mm) medyan
HU'dan, parankim değeri damar dışı akciğerin medyanından alınır. Böylece
kontrastsız çekimde (lümen ~+40) eşik kendiliğinden kayar.

Ölçülen kazanç (gerçek hasta, arter): hacim 103 -> 43 cm³, maskenin damar
yoğunluğunda olan kısmı %26 -> %61.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

# Rafine sonrası kalan kırıntı bileşenler atılır; yoksa ağaç toz hâline gelir.
MIN_BILESEN_VOKSEL = 50
# Lümen örneklemesi için maskenin bu kadar derini "kesin damar" sayılır.
LUMEN_DERINLIGI_MM = 2.0


def esigi_olc(ct: np.ndarray, damar: np.ndarray, akciger: np.ndarray,
              zoom) -> tuple[float, float, float]:
    """Lümen ve parankim HU'sunu ölçüp aradaki yarı-hacim eşiğini döndürür.

    Döndürür: (esik, lumen_hu, parankim_hu)
    """
    ic = ndimage.distance_transform_edt(damar, sampling=zoom)
    derin = damar & (ic >= LUMEN_DERINLIGI_MM)
    if derin.sum() < 200:          # çok ince ağaç: maskenin tamamını kullan
        derin = damar
    lumen = float(np.median(ct[derin])) if derin.any() else 0.0

    disari = akciger & ~ndimage.binary_dilation(damar, iterations=3)
    parankim = float(np.median(ct[disari])) if disari.any() else -800.0

    return (lumen + parankim) / 2.0, lumen, parankim


def rafine_et(ct: np.ndarray, damar: np.ndarray, akciger: np.ndarray,
              zoom) -> tuple[np.ndarray, dict]:
    """Damar maskesini görüntü kanıtına göre daraltır.

    ct      : HU biriminde BT hacmi
    damar   : ikili damar maskesi
    akciger : ikili akciğer maskesi (parankim örneklemesi için)
    """
    esik, lumen, parankim = esigi_olc(ct, damar, akciger, zoom)

    rafine = damar & (ct > esik)
    # Eşik, lümen içindeki tek tük düşük voksellere de takılabiliyor; kapanış
    # damarı delik deşik bırakmayı önler. Maskenin dışına taşmaması şart.
    rafine = ndimage.binary_closing(rafine, iterations=1) & damar

    etiket, n = ndimage.label(rafine)
    if n:
        boylar = ndimage.sum(rafine, etiket, range(1, n + 1))
        tut = [i + 1 for i, b in enumerate(boylar) if b >= MIN_BILESEN_VOKSEL]
        rafine = np.isin(etiket, tut)

    voksel_cm3 = float(np.prod(zoom)) / 1000.0
    bilgi = {
        "esik_hu": esik,
        "lumen_hu": lumen,
        "parankim_hu": parankim,
        "once_cm3": float(damar.sum()) * voksel_cm3,
        "sonra_cm3": float(rafine.sum()) * voksel_cm3,
    }
    bilgi["azalma"] = (1 - bilgi["sonra_cm3"] / bilgi["once_cm3"]) if bilgi["once_cm3"] else 0.0
    return rafine, bilgi
