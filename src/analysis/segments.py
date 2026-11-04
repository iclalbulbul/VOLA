"""Bronkopulmoner segmentleri hava yolu dallanmasından yaklaşık olarak çıkarır.

YAKLAŞIM
--------
Her bronkopulmoner segment, kendisini havalandıran segmental bronş tarafından
tanımlanır. Bu modül o tanımı uygular:

  1. Hava yolu maskesi iskeletleştirilir (tek voksel kalınlığında ağaç).
  2. Her lobun içindeki iskeletten dallanma noktaları çıkarılır; geriye kalan
     bağlantılı parçalar tek tek bronş dalı olur.
  3. Bu dallar konumlarına göre, lobun segment sayısı kadar gruba toplanır.
  4. Lob parankimindeki her voksel EN YAKIN dal grubuna atanır.

Sınırlar yaklaşıktır ve bu kasıtlıdır: gerçek segment sınırları intersegmental
venlerle belirlenir, BT'de çıplak gözle de kesin seçilemez; göğüs cerrahisi
pratiğinde de yaklaşık çizilir.

DENENİP ELENEN YÖNTEM
---------------------
Önce ağaç, lober bronştan başlayıp dallanma noktalarından aşağı yürünerek
doğrudan n alt ağaca bölünüyordu. Gerçek hastada ölçüldü ve çalışmadı:

  - "En kalın dalı böl" ile her adımda bir dev bir cüce alt ağaç çıkıyor; dev
    alt ağacın iskeleti lobun tamamını kat ettiği için en-yakın-dal ataması
    hacmin %90'ını ona veriyordu (sağ alt lobda S6 689 cm3, S7-S8 boş).
  - Kuşak sırasına (FIFO) geçmek üst loblarda düzeltti ama alt loblarda aynı
    kaldı; yürüyüş alt loblarda yalnızca 1-3 dal üretebiliyordu.
  - Yürüyüşü lob maskesiyle sınırlamak durumu kötüleştirdi: hiler segmental
    bronşlar parankim maskesinin dışında, mediastinal olukta seyrettiği için
    bağlantı kopuyor ve sağ alt lob tamamen boş çıkıyordu.

Doğrudan ayrıştırma (dallanma noktalarını çıkarıp bağlantılı parçaları saymak)
aynı hastada lob başına 58/21/37/12/37 dal verdi; gereken 3/2/5/4/4 olduğundan
fazlasıyla yeterli. Bu yüzden ağaç yürüyüşü bırakıldı.

NUMARALANDIRMA
--------------
Segmentler apikal/posterior gibi isimlerle değil S numaralarıyla etiketlenir:
bir dalın anatomik kimliğini konumundan tahmin etmek hataya açıktır,
numaralandırma yanlış isimlendirme riskini ortadan kaldırır. Numaraların lob
içindeki sırası yine de konuma göre verilir (SIRA_KURALI) ve YAKLAŞIKTIR.

Lingula sol üst lobun parçası sayılır (S4-S5); sağ orta lobun soldaki
karşılığıdır. Sol akciğerde S7 yoktur. Toplam: sağ 10, sol 8.

Bu bir TANI ARACI DEĞİLDİR.
"""

from __future__ import annotations

import os

import nibabel as nib
import numpy as np
from scipy import ndimage

# Lob başına segmentler. Sıra, SIRA_KURALI ile belirlenen konumsal sıradır.
LOB_SEGMENTLERI = {
    "lung_upper_lobe_right": ["S1", "S2", "S3"],
    "lung_middle_lobe_right": ["S4", "S5"],
    "lung_lower_lobe_right": ["S6", "S7", "S8", "S9", "S10"],
    "lung_upper_lobe_left": ["S1+2", "S3", "S4", "S5"],
    "lung_lower_lobe_left": ["S6", "S8", "S9", "S10"],
}

# Her segmentin konumsal imzası, RAS dünya koordinatlarında (x sağa, y öne,
# z yukarı artar):
#   ust/alt = en yukarıdaki / en aşağıdaki
#   on/arka = en öndeki / en arkadaki
#   yan/ic  = en dış yandaki / orta hatta en yakın
SIRA_KURALI = {
    "lung_upper_lobe_right": {"S1": "ust", "S2": "arka", "S3": "on"},
    "lung_middle_lobe_right": {"S4": "yan", "S5": "ic"},
    "lung_lower_lobe_right": {"S6": "ust", "S7": "ic", "S8": "on",
                              "S9": "yan", "S10": "arka"},
    "lung_upper_lobe_left": {"S1+2": "ust", "S3": "on", "S4": "yan", "S5": "alt"},
    "lung_lower_lobe_left": {"S6": "ust", "S8": "on", "S9": "yan", "S10": "arka"},
}

# Bir iskelet parçasının gerçek dal sayılması için en az voksel sayısı.
# İskeletleştirme, gerçek bronşa karşılık gelmeyen 1-2 vokselllik çıkıntılar
# (spur) üretiyor; bunlar grup ağırlık merkezlerini bozuyordu.
MIN_DAL_VOKSEL = 3


def _yukle(seg_dir: str, ad: str):
    yol = os.path.join(seg_dir, ad + ".nii.gz")
    return nib.load(yol) if os.path.exists(yol) else None


def _hava_yolu_iskeleti(seg_dir: str):
    """Hava yolu maskesini okur, en büyük bileşeni alıp iskeletleştirir."""
    from skimage.morphology import skeletonize

    img = _yukle(seg_dir, "lung_airways")
    if img is None:
        raise FileNotFoundError(
            "lung_airways.nii.gz yok; TotalSegmentator 'lung_vessels' görevi çalışmalı"
        )
    hava = img.get_fdata(dtype=np.float32) > 0.5

    trakea = _yukle(seg_dir, "trachea")
    if trakea is not None:
        hava = hava | (trakea.get_fdata(dtype=np.float32) > 0.5)

    # Kopuk parçalar sahte dal üretir; en büyük bağlantılı bileşen alınır.
    etiket, n = ndimage.label(hava)
    if n > 1:
        boy = ndimage.sum(hava, etiket, range(1, n + 1))
        hava = etiket == (int(np.argmax(boy)) + 1)

    return skeletonize(hava), img


def _komsu_sayisi(isk: np.ndarray) -> np.ndarray:
    """Her iskelet vokselinin 26-komşuluktaki iskelet komşusu sayısı."""
    cekirdek = np.ones((3, 3, 3), dtype=np.uint8)
    cekirdek[1, 1, 1] = 0
    return ndimage.convolve(isk.astype(np.uint8), cekirdek, mode="constant") * isk


def _dallara_ayir(ic_iskelet: np.ndarray, komsu: np.ndarray) -> list:
    """İskeleti dallanma noktalarından keserek ayrı bronş dallarına böler.

    Komşu sayısı 3 ve üzeri olan voksel bir dallanma noktasıdır. Bunlar
    çıkarılınca geriye kalan bağlantılı parçaların her biri tek bir daldır.
    """
    parca = ic_iskelet & (komsu < 3)
    etiket, n = ndimage.label(parca, structure=np.ones((3, 3, 3)))
    if n == 0:
        return []
    dallar = []
    for i in range(1, n + 1):
        vokseller = np.argwhere(etiket == i)
        if len(vokseller) >= MIN_DAL_VOKSEL:
            dallar.append(vokseller)
    return dallar


def _ras_merkez(affine: np.ndarray, vokseller: np.ndarray) -> np.ndarray:
    v = np.asarray(vokseller, dtype=float).mean(axis=0)
    # NIfTI affine RAS+ verir: x sağa, y öne, z yukarı artar.
    return (affine @ np.array([v[0], v[1], v[2], 1.0]))[:3]


def _dallari_grupla(affine: np.ndarray, dallar: list, n: int):
    """Dalları konumsal olarak n gruba toplar.

    Gruplama, dalın ağırlık merkezinin RAS koordinatı üzerinden k-ortalamalar
    ile yapılır; her dal kendi voksel sayısıyla ağırlıklandırılır, böylece kısa
    dallar uzun dallar kadar etkili olmaz.
    """
    if len(dallar) <= n:
        return [np.asarray(d) for d in dallar], \
               [_ras_merkez(affine, d) for d in dallar]

    from sklearn.cluster import KMeans

    merkez = np.asarray([_ras_merkez(affine, d) for d in dallar], dtype=float)
    agirlik = np.asarray([len(d) for d in dallar], dtype=float)

    km = KMeans(n_clusters=n, n_init=10, random_state=42)
    etiket = km.fit_predict(merkez, sample_weight=agirlik)

    gruplar, merkezler = [], []
    for g in range(n):
        uyeler = [dallar[i] for i in range(len(dallar)) if etiket[i] == g]
        if not uyeler:
            continue
        birlesik = np.vstack(uyeler)
        gruplar.append(birlesik)
        merkezler.append(_ras_merkez(affine, birlesik))
    return gruplar, merkezler


def _segmentleri_sirala(etiketler: list, kural: dict, merkezler: list,
                        sol_akciger: bool) -> dict:
    """Dal gruplarını konumsal imzalarına göre S numaralarına eşler (greedy).

    Her etiket için en uygun grup seçilir, seçilen grup bir daha kullanılmaz.
    Bu eşleme YAKLAŞIKTIR: gerçek anatomik kimlik bronşun çıkış sırasıyla
    belirlenir, konumla değil.
    """
    merkez = np.asarray(merkezler, dtype=float)
    # Dış yan yön: sol akciğerde x'in negatif yönüdür.
    yan = -merkez[:, 0] if sol_akciger else merkez[:, 0]
    skorlar = {
        "ust": merkez[:, 2], "alt": -merkez[:, 2],
        "on": merkez[:, 1], "arka": -merkez[:, 1],
        "yan": yan, "ic": -yan,
    }
    atama, kullanilan = {}, []
    for etiket in etiketler:
        s = skorlar[kural[etiket]].astype(float).copy()
        if kullanilan:
            s[kullanilan] = -np.inf
        i = int(np.argmax(s))
        atama[etiket] = i
        kullanilan.append(i)
    return atama


def segmentleri_cikar(seg_dir: str, cikti_dir: str | None = None) -> dict:
    """Her lob için yaklaşık bronkopulmoner segment maskeleri üretir.

    seg_dir   : TotalSegmentator çıktısı ('total' + 'lung_vessels' çalışmış olmalı)
    cikti_dir : verilirse her segment ayrı .nii.gz olarak yazılır

    Döndürür: {"segmentler": [...], "uyarilar": [...]}
    """
    isk, hava_img = _hava_yolu_iskeleti(seg_dir)
    affine = hava_img.affine
    zooms = np.asarray(hava_img.header.get_zooms()[:3], dtype=float)
    voksel_cm3 = float(np.prod(zooms)) / 1000.0

    if not isk.any():
        raise RuntimeError("hava yolu iskeleti boş")
    komsu = _komsu_sayisi(isk)

    sonuc_etiket = np.zeros(isk.shape, dtype=np.int16)
    segmentler, uyarilar = [], []
    sayac = 0

    for lob_ad, etiketler in LOB_SEGMENTLERI.items():
        lob_img = _yukle(seg_dir, lob_ad)
        if lob_img is None:
            uyarilar.append(f"{lob_ad} maskesi yok, atlandı")
            continue
        lob = lob_img.get_fdata(dtype=np.float32) > 0.5
        if not lob.any():
            uyarilar.append(f"{lob_ad} boş, atlandı")
            continue

        # Hiler bronşlar parankim maskesinin hemen dışında seyredebildiği için
        # lob hafifçe genişletilir; aksi halde lobun kendi dalları kaçırılıyor.
        lob_genis = ndimage.binary_dilation(lob, iterations=2)
        dallar = _dallara_ayir(isk & lob_genis, komsu)
        if not dallar:
            uyarilar.append(f"{lob_ad}: lob içinde hava yolu dalı bulunamadı")
            continue

        istenen = len(etiketler)
        if len(dallar) < istenen:
            uyarilar.append(
                f"{lob_ad}: yalnızca {len(dallar)} dal bulundu, "
                f"{istenen} segment isteniyordu"
            )

        gruplar, merkezler = _dallari_grupla(affine, dallar, istenen)
        kullanilacak = etiketler[:len(gruplar)]
        atama = _segmentleri_sirala(kullanilacak, SIRA_KURALI[lob_ad],
                                    merkezler, lob_ad.endswith("_left"))

        # Tohum: her dal grubunun iskelet vokselleri
        tohum = np.zeros(isk.shape, dtype=np.int32)
        yerel = {}
        for sira, etiket in enumerate(kullanilacak, start=1):
            g = gruplar[atama[etiket]]
            tohum[g[:, 0], g[:, 1], g[:, 2]] = sira
            yerel[sira] = etiket

        # Lobun her vokselini en yakın dal grubuna ata. distance_transform_edt
        # tohum olmayan her voksel için en yakın tohumun indeksini verir;
        # sampling voksel anizotropisini hesaba katar.
        #
        # Tam hacimde çalıştırmak pahalı: 512x512x225 için yalnızca indeks dizisi
        # ~1,4 GB ve bu her lob için tekrarlanıyor. Lobun sınırlayıcı kutusuna
        # kırpıyoruz.
        kutu = ndimage.find_objects(lob.astype(np.uint8))[0]
        kutu = tuple(slice(max(0, s.start - 2), min(b, s.stop + 2))
                     for s, b in zip(kutu, lob.shape))
        tohum_k = tohum[kutu]
        if not tohum_k.any():
            uyarilar.append(f"{lob_ad}: tohum lobun kutusuna düşmedi")
            continue
        _, indeksler = ndimage.distance_transform_edt(
            tohum_k == 0, sampling=zooms, return_indices=True
        )
        lob_segment = np.zeros(lob.shape, dtype=np.int32)
        lob_segment[kutu] = np.where(lob[kutu], tohum_k[tuple(indeksler)], 0)

        for sira, etiket in yerel.items():
            maske = lob_segment == sira
            hacim = float(maske.sum()) * voksel_cm3
            if hacim <= 0:
                uyarilar.append(f"{lob_ad} {etiket}: boş çıktı")
                continue
            sayac += 1
            sonuc_etiket[maske] = sayac
            kayit = {"lob": lob_ad, "etiket": etiket, "kod": sayac,
                     "hacim_cm3": hacim}

            if cikti_dir:
                os.makedirs(cikti_dir, exist_ok=True)
                taraf = "sol" if lob_ad.endswith("_left") else "sag"
                dosya = f"segment_{taraf}_{etiket.replace('+', '_')}.nii.gz"
                nib.save(nib.Nifti1Image(maske.astype(np.uint8), affine),
                         os.path.join(cikti_dir, dosya))
                kayit["dosya"] = dosya

            segmentler.append(kayit)

    if cikti_dir and segmentler:
        nib.save(nib.Nifti1Image(sonuc_etiket, affine),
                 os.path.join(cikti_dir, "segmentler_etiket.nii.gz"))

    uyarilar.append(
        "Segment sınırları hava yolu dallanmasından türetilmiş YAKLAŞIK "
        "sınırlardır. Gerçek sınırlar intersegmental venlerle belirlenir ve "
        "BT'de kesin seçilemez. S numaralarının anatomik karşılığı konumdan "
        "tahmin edilmiştir. Tanısal amaçla kullanmayın."
    )
    return {"segmentler": segmentler, "uyarilar": uyarilar}
