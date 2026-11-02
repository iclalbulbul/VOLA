"""Lob denetimini rezeksiyon gecirmemis hastalarda calistirip yanlis alarm olcer.

Task06_Lung hastalari tumorlu ama lobektomi gecirmemis; dolayisiyla denetimin
BU hastalarda sessiz kalmasi beklenir. Isaretlenen her hasta yanlis alarmdir.
"""
import json
import os
import shutil
import subprocess
import sys
import time

PROJE = sys.argv[1]
CIKTI = sys.argv[2]
HASTALAR = sys.argv[3:]

sys.path.insert(0, PROJE)
from src.analysis.lobe_qc import denetle  # noqa: E402

LOBLAR = ["lung_upper_lobe_left", "lung_lower_lobe_left", "lung_upper_lobe_right",
          "lung_middle_lobe_right", "lung_lower_lobe_right"]

python = os.path.join(PROJE, "venv", "Scripts", "python.exe")
sonuclar = []

for i, ct in enumerate(HASTALAR, 1):
    ad = os.path.basename(ct).replace(".nii.gz", "")
    seg = os.path.join(CIKTI, "seg_" + ad)
    t0 = time.time()
    print(f"[{i}/{len(HASTALAR)}] {ad} segmente ediliyor...", flush=True)

    r = subprocess.run(
        [python, "-m", "totalsegmentator.bin.TotalSegmentator",
         "-i", ct, "-o", seg, "--roi_subset", *LOBLAR],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if r.returncode != 0:
        print(f"    BASARISIZ: {(r.stderr or '')[-300:]}", flush=True)
        sonuclar.append({"hasta": ad, "hata": True})
        continue

    try:
        s = denetle(ct, seg)
    except Exception as e:
        print(f"    denetim hatasi: {e}", flush=True)
        sonuclar.append({"hasta": ad, "hata": True})
        shutil.rmtree(seg, ignore_errors=True)
        continue

    supheli = [l for l in s["loblar"] if l["supheli"]]
    kayit = {
        "hasta": ad,
        "hata": False,
        "uyari_sayisi": len(s["uyarilar"]),
        "supheli_loblar": [(l["etiket"], round(l["sapma"] * 100)) for l in supheli],
        "sol_oran": s["taraf"]["sol_oran"],
        "loblar": [{"etiket": l["etiket"], "sapma": l["sapma"], "oran": l["oran"]}
                   for l in s["loblar"]],
    }
    sonuclar.append(kayit)
    durum = "TEMIZ" if not s["uyarilar"] else "ISARETLENDI " + str(kayit["supheli_loblar"])
    print(f"    {durum}  (sol %{s['taraf']['sol_oran']*100:.0f})  {time.time()-t0:.0f} sn",
          flush=True)

    # Disk doldurmasin; olcumler alindi, maskelere artik ihtiyac yok.
    shutil.rmtree(seg, ignore_errors=True)

with open(os.path.join(CIKTI, "qc_dogrulama.json"), "w", encoding="utf-8") as f:
    json.dump(sonuclar, f, ensure_ascii=False, indent=2)

gecerli = [s for s in sonuclar if not s["hata"]]
isaretli = [s for s in gecerli if s["uyari_sayisi"] > 0]
print()
print(f"Degerlendirilen hasta : {len(gecerli)}")
print(f"Isaretlenen (yanlis alarm): {len(isaretli)}")
if gecerli:
    print(f"Yanlis alarm orani    : %{len(isaretli)/len(gecerli)*100:.0f}")
for s in isaretli:
    print("   ", s["hasta"], s["supheli_loblar"])
