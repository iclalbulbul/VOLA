"""Dagitim paketini (dist/<ad>) release ZIP'ine cevirir.

Neden kendi arsivleyicimiz var: .NET'in ZipFile.CreateFromDirectory'si yol
ayiracini Windows'ta ters egik cizgi ("VOLA-CPU\file") yaziyor. ZIP standardi
ileri egik cizgi istiyor; aksi halde arsiv macOS/Linux'ta tek bir uzun isimli
dosya olarak aciliyor. Python'un zipfile'i dogru ayiraci yaziyor.

Kullanim:
    python packaging/make_release_zip.py VOLA-CPU
    python packaging/make_release_zip.py VOLA --name VOLA-GPU-win64
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Pakete GIRMEYECEK calisma klasorleri (paket koku altindaki goreli yollar).
#
# NEDEN: dist/<paket> klasoru gelistirme sirasinda uygulamanin calisma dizini
# olarak kullaniliyor. Uygulama analiz yaptikca buralara hasta kaynakli cikti
# yaziyor ve ZIP ureticisi klasoru oldugu gibi arsivledigi icin bunlar
# release'e giriyordu. Olculdu: CPU paketinde 117 dosya (35 MB organ
# maskesi), GPU paketinde 138 MB cevrilmis BT hacmi + 114 MB STL + 41 MB GLB.
#
# Klasorler SILINMIYOR -- paket calisma dizini olarak kullanilmaya devam
# ediyor, yalnizca arsive alinmiyorlar. Uygulama ilk caliştiginda kendisi
# olusturdugu icin bos birakilmalari sorun degil; bos kalmasinlar diye
# .gitkeep benzeri bir seye de ihtiyac yok (build_package bunlari yaratiyor).
DISLANAN_DIZINLER = {
    os.path.join("outputs", "totalseg_temp"),
    os.path.join("outputs", "meshes_combined"),
    os.path.join("outputs", "meshes_full"),
    os.path.join("outputs", "meshes"),
    os.path.join("outputs", "unity_export"),
    "data",
}


def _dislanir_mi(rel_dir: str) -> bool:
    """rel_dir, dislanan bir dizin veya onun alt dizini mi?"""
    rel_dir = rel_dir.replace("/", os.sep).strip(os.sep)
    for d in DISLANAN_DIZINLER:
        if rel_dir == d or rel_dir.startswith(d + os.sep):
            return True
    return False


def collect(src_dir: str) -> list:
    files = []
    atlanan = 0
    for base, dirs, names in os.walk(src_dir):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        rel_base = os.path.relpath(base, src_dir)
        if rel_base != "." and _dislanir_mi(rel_base):
            atlanan += len(names)
            dirs[:] = []          # alt dizinlere hic inme
            continue
        for n in names:
            files.append(os.path.join(base, n))
    if atlanan:
        print(f"  calisma ciktisi arsive alinmadi: {atlanan:,} dosya "
              f"({', '.join(sorted(DISLANAN_DIZINLER))})")
    return files


def build(package: str, out_name: str | None = None) -> str:
    src_dir = os.path.join(ROOT, "dist", package)
    if not os.path.isdir(src_dir):
        raise SystemExit(f"paket bulunamadi: {src_dir}")

    out_dir = os.path.join(ROOT, "dist", "_release")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, (out_name or f"{package}-win64") + ".zip")

    files = collect(src_dir)
    total = sum(os.path.getsize(f) for f in files)
    print(f"  {len(files):,} dosya, {total / 1e9:.2f} GB -> {os.path.basename(out_path)}")

    tmp_path = out_path + ".part"
    done = 0
    started = time.time()
    # ZIP64 buyuk arsivler icin sart (2 GB ustu / 65k ustu dosya).
    with zipfile.ZipFile(tmp_path, "w", zipfile.ZIP_DEFLATED,
                         compresslevel=6, allowZip64=True) as zf:
        for i, path in enumerate(files, 1):
            rel = os.path.relpath(path, os.path.dirname(src_dir))
            # ZIP standardi: her zaman ileri egik cizgi.
            zf.write(path, rel.replace(os.sep, "/"))
            done += os.path.getsize(path)
            if i % 500 == 0 or i == len(files):
                pct = done / total * 100 if total else 100
                elapsed = time.time() - started
                print(f"    {pct:5.1f}%  {i:,}/{len(files):,} dosya  "
                      f"{elapsed:4.0f} sn", flush=True)

    os.replace(tmp_path, out_path)
    size = os.path.getsize(out_path)
    print(f"  bitti: {size / 1e6:,.0f} MB  (sikistirma {size / total:.0%})")
    return out_path


def main(argv) -> int:
    ap = argparse.ArgumentParser(description="Release ZIP uret")
    ap.add_argument("package", help="dist/ altindaki paket klasoru, orn. VOLA-CPU")
    ap.add_argument("--name", default=None, help="Cikti dosya adi (uzantisiz)")
    args = ap.parse_args(argv[1:])
    build(args.package, args.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
