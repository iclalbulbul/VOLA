"""Buyuk bir ZIP'i GitHub release'e sigacak parcalara boler.

NEDEN
-----
GitHub release varliklari icin dosya basina ust sinir 2 GB. GPU paketi
sikistirilmis halde ~3,2 GB oldugu icin tek dosya olarak yuklenemiyor.
Kutuphane kirpma yolu aritmetikle kapali: 2 GB'in altina inmek icin
~1,44 GB sikistirilmis (yaklasik 2,9 GB acik) atmak gerekiyor, oysa
kullanilmadigindan suphelenilen kutuphanelerin toplami ~1 GB acik.

Bu yuzden dosya ham baytlardan bolunuyor (ZIP'in kendi "spanned archive"
bicimi DEGIL). Parcalar sirayla birlestirilince ORIJINAL dosyanin birebir
aynisi olusur; birlestirme icin ozel bir arac gerekmez, Windows'un kendi
'copy /b' komutu yeter.

URETILENLER
-----------
    <ad>.zip.001, .002, ...   parcalar
    <ad>_BIRLESTIR.bat        tek tiklamayla birlestirme (Windows)
    <ad>.sha256.txt           butunluk dogrulamasi

Kullanim:
    python packaging/zip_parcala.py dist/_release/VOLA-GPU-win64.zip
    python packaging/zip_parcala.py <dosya> --parca-mb 1700
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys

# 2 GB sinirinin guvenli altinda kalinir; GitHub'in sayma bicimi (GB mi GiB mi)
# konusunda risk alinmaz.
VARSAYILAN_PARCA_MB = 1500
OKUMA_BLOGU = 8 * 1024 * 1024


def sha256(yol: str) -> str:
    h = hashlib.sha256()
    with open(yol, "rb") as f:
        for blok in iter(lambda: f.read(OKUMA_BLOGU), b""):
            h.update(blok)
    return h.hexdigest()


def parcala(kaynak: str, parca_mb: int) -> list:
    parca_boyu = parca_mb * 1024 * 1024
    toplam = os.path.getsize(kaynak)
    adet = (toplam + parca_boyu - 1) // parca_boyu
    print(f"kaynak : {os.path.basename(kaynak)}  {toplam / 1e9:.2f} GB")
    print(f"parca  : {adet} adet x {parca_mb} MB\n")

    parcalar = []
    with open(kaynak, "rb") as f:
        for i in range(1, adet + 1):
            hedef = f"{kaynak}.{i:03d}"
            yazilan = 0
            with open(hedef, "wb") as cikti:
                while yazilan < parca_boyu:
                    blok = f.read(min(OKUMA_BLOGU, parca_boyu - yazilan))
                    if not blok:
                        break
                    cikti.write(blok)
                    yazilan += len(blok)
            parcalar.append(hedef)
            print(f"  {os.path.basename(hedef)}  {yazilan / 1e9:.2f} GB")
    return parcalar


def bat_yaz(kaynak: str, parcalar: list, ozet: str) -> str:
    ad = os.path.basename(kaynak)
    adlar = " + ".join(os.path.basename(p) for p in parcalar)
    yol = os.path.join(os.path.dirname(kaynak),
                       os.path.splitext(ad)[0] + "_BIRLESTIR.bat")
    icerik = f"""@echo off
chcp 65001 >nul
echo.
echo  VOLA GPU surumu - parcalari birlestirme
echo  ========================================
echo.
echo  Bu dosyayi, indirdiginiz butun parcalarla AYNI KLASORDE calistirin.
echo.
pause

copy /b {adlar} "{ad}"

if errorlevel 1 (
  echo.
  echo  HATA: birlestirme basarisiz. Butun parcalar ayni klasorde mi?
  pause
  exit /b 1
)

echo.
echo  Birlestirildi: {ad}
echo.
echo  Butunluk kontrolu ^(SHA-256^) yapiliyor, bu biraz surebilir...
for /f "skip=1 tokens=1" %%H in ('certutil -hashfile "{ad}" SHA256') do (
  if not defined HESAPLANAN set "HESAPLANAN=%%H"
)
echo    beklenen : {ozet}
echo    hesaplanan: %HESAPLANAN%
if /i "%HESAPLANAN%"=="{ozet}" (
  echo    SONUC: DOGRULANDI
  echo.
  echo  Artik {ad} dosyasini acabilirsiniz. Parcalari silebilirsiniz.
) else (
  echo    SONUC: UYUSMUYOR - parcalar eksik veya bozuk inmis olabilir.
)
echo.
pause
"""
    with open(yol, "w", encoding="utf-8") as f:
        f.write(icerik)
    return yol


def main(argv) -> int:
    ap = argparse.ArgumentParser(description="Buyuk ZIP'i parcalara boler")
    ap.add_argument("dosya")
    ap.add_argument("--parca-mb", type=int, default=VARSAYILAN_PARCA_MB)
    args = ap.parse_args(argv[1:])

    if not os.path.isfile(args.dosya):
        raise SystemExit(f"dosya bulunamadi: {args.dosya}")

    print("SHA-256 hesaplaniyor...", flush=True)
    ozet = sha256(args.dosya)
    print(f"  {ozet}\n")

    parcalar = parcala(args.dosya, args.parca_mb)

    ozet_yolu = args.dosya + ".sha256.txt"
    with open(ozet_yolu, "w", encoding="utf-8") as f:
        f.write(f"{ozet}  {os.path.basename(args.dosya)}\n")

    bat = bat_yaz(args.dosya, parcalar, ozet.upper())
    print(f"\nbirlestirme betigi: {os.path.basename(bat)}")
    print(f"ozet dosyasi      : {os.path.basename(ozet_yolu)}")
    print(f"\nRelease'e yuklenecek {len(parcalar) + 2} dosya hazir.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))


# ---------------------------------------------------------------------------
# RELEASE'E YUKLERKEN DIKKAT
# ---------------------------------------------------------------------------
#
# 1. VARLIK ID'LERI IKI FARKLI BICIMDE GELIYOR.
#    `gh release view --json assets` komutu `.id` alaninda GraphQL node_id'si
#    dondurur ("RA_kwDOURVuKc4rZyQK"), REST API'nin DELETE/PATCH icin
#    bekledigi sayisal id'yi degil. Bu karistirildi ve YENI yuklenen varlik
#    silindi (25 dakikalik yukleme bosa gitti).
#
#    Dogrusu:  gh api repos/<sahip>/<repo>/releases/<id>/assets --jq '.[].id'
#
# 2. ONCE YUKLE, SONRA SIL, EN SON ADLANDIR.
#    `gh release upload --clobber` eski varligi UPLOAD'DAN ONCE siliyor;
#    yukleme koparsa release indirilebilir dosyasiz kaliyor (bu da yasandi).
#    800 MB'lik yukleme bu baglantida ~25 dakika suruyor ve HTTP 408
#    verebiliyor, yani kopma ihtimali gercek.
#
#    Guvenli sira:
#      a) yeni dosyayi GECICI adla yukle      (release bu sirada saglam kalir)
#      b) eski varligi sayisal id ile sil
#      c) yeni varligi PATCH ile dogru ada cevir
