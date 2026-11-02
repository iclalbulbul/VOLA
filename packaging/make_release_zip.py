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


def collect(src_dir: str) -> list:
    files = []
    for base, dirs, names in os.walk(src_dir):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        for n in names:
            files.append(os.path.join(base, n))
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
