"""Segment cikarimini birden cok hastada calistirip guvenilirligini olcer.

Her hasta icin olculenler:
  - uretilen segment sayisi (beklenen 18)
  - lob basina bulunan brons dali sayisi
  - lob ici hacim dengesi (en kucuk / en buyuk segmentin lob payi)
  - her segmentin tek parca olup olmadigi
  - uyarilar
"""
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import nibabel as nib
from scipy import ndimage

PROJE = sys.argv[1]
CIKTI = sys.argv[2]
HASTALAR = sys.argv[3:]

sys.path.insert(0, PROJE)
from src.analysis.segments import (  # noqa: E402
    LOB_SEGMENTLERI, _dallara_ayir, _hava_yolu_iskeleti, _komsu_sayisi,
    segmentleri_cikar,
)

LOBLAR = list(LOB_SEGMENTLERI)
python = os.path.join(PROJE, "venv", "Scripts", "python.exe")
TS = [python, "-m", "totalsegmentator.bin.TotalSegmentator"]

sonuclar = []

for i, ct in enumerate(HASTALAR, 1):
    ad = os.path.basename(ct).replace(".nii.gz", "")
    seg = os.path.join(CIKTI, "seg_" + ad)
    t0 = time.time()
    print(f"[{i}/{len(HASTALAR)}] {ad}", flush=True)

    try:
        # 1) Loblar
        r = subprocess.run(TS + ["-i", ct, "-o", seg, "--roi_subset", *LOBLAR],
                           capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
        if r.returncode != 0:
            raise RuntimeError("lob segmentasyonu: " + (r.stderr or "")[-200:])

        # 2) Hava yolu + damarlar
        r = subprocess.run(TS + ["-i", ct, "-o", seg, "-ta", "lung_vessels"],
                           capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
        if r.returncode != 0:
            raise RuntimeError("lung_vessels: " + (r.stderr or "")[-200:])

        # 3) Lob basina bulunan dal sayisi (cikarimdan bagimsiz olcum)
        isk, _ = _hava_yolu_iskeleti(seg)
        komsu = _komsu_sayisi(isk)
        dal_sayisi = {}
        for lob in LOBLAR:
            yol = os.path.join(seg, lob + ".nii.gz")
            if not os.path.exists(yol):
                dal_sayisi[lob] = 0
                continue
            m = nib.load(yol).get_fdata(dtype=np.float32) > 0.5
            genis = ndimage.binary_dilation(m, iterations=2)
            dal_sayisi[lob] = len(_dallara_ayir(isk & genis, komsu))

        # 4) Segment cikarimi
        cik = os.path.join(seg, "segmentler")
        s = segmentleri_cikar(seg, cik)

        # 5) Denge ve butunluk
        lob_tot = {}
        for x in s["segmentler"]:
            lob_tot[x["lob"]] = lob_tot.get(x["lob"], 0.0) + x["hacim_cm3"]
        paylar = [x["hacim_cm3"] / lob_tot[x["lob"]] for x in s["segmentler"]]

        etk_yolu = os.path.join(cik, "segmentler_etiket.nii.gz")
        butunluk = []
        if os.path.exists(etk_yolu):
            etk = nib.load(etk_yolu).get_fdata(dtype=np.float32).astype(int)
            for v in range(1, etk.max() + 1):
                m = etk == v
                if not m.any():
                    continue
                lb, n = ndimage.label(m)
                boy = ndimage.sum(m, lb, range(1, n + 1))
                butunluk.append(float(boy.max() / m.sum()))

        kayit = {
            "hasta": ad, "hata": None,
            "segment_sayisi": len(s["segmentler"]),
            "dal_sayisi": dal_sayisi,
            "en_kucuk_pay": float(min(paylar)) if paylar else None,
            "en_buyuk_pay": float(max(paylar)) if paylar else None,
            "en_dusuk_butunluk": float(min(butunluk)) if butunluk else None,
            "toplam_cm3": float(sum(lob_tot.values())),
            "uyarilar": s["uyarilar"][:-1],      # son madde sabit sorumluluk notu
            "sure_sn": round(time.time() - t0),
        }
        print(f"    segment={kayit['segment_sayisi']}/18  "
              f"dal={list(dal_sayisi.values())}  "
              f"pay {kayit['en_kucuk_pay']*100:.0f}-{kayit['en_buyuk_pay']*100:.0f}%  "
              f"butunluk>={kayit['en_dusuk_butunluk']*100:.1f}%  "
              f"{kayit['sure_sn']} sn", flush=True)
        for u in kayit["uyarilar"]:
            print("      UYARI:", u, flush=True)

    except Exception as e:
        kayit = {"hasta": ad, "hata": str(e)[:300]}
        print("    BASARISIZ:", kayit["hata"], flush=True)

    sonuclar.append(kayit)
    shutil.rmtree(seg, ignore_errors=True)   # disk doldurmasin

with open(os.path.join(CIKTI, "segment_dogrulama.json"), "w", encoding="utf-8") as f:
    json.dump(sonuclar, f, ensure_ascii=False, indent=2)

gecerli = [s for s in sonuclar if not s.get("hata")]
tam = [s for s in gecerli if s["segment_sayisi"] == 18]
print()
print("=" * 58)
print(f"degerlendirilen hasta : {len(gecerli)}")
print(f"18/18 segment ureten  : {len(tam)}")
if gecerli:
    print(f"en dusuk butunluk     : "
          f"%{min(s['en_dusuk_butunluk'] for s in gecerli)*100:.1f}")
    print(f"en kucuk segment payi : "
          f"%{min(s['en_kucuk_pay'] for s in gecerli)*100:.1f}")
    print(f"ortalama sure         : "
          f"{sum(s['sure_sn'] for s in gecerli)/len(gecerli):.0f} sn")
print("=" * 58)
