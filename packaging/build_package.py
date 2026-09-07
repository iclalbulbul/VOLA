"""LungViewer dagitim paketi olusturur (Windows).

Neden PyInstaller ile her seyi paketlemiyoruz:
  torch/MONAI/TotalSegmentator gibi dev kutuphanelerde PyInstaller'in
  "Looking for dynamic libraries" adimi saatlerce suruyor ve donmus gibi
  gorunuyor. Bunun yerine:
    - gomulu (embeddable) Python indirilir  -> tasinabilir, dagitilabilir
    - venv'deki site-packages oraya kopyalanir
    - sadece KUCUK launcher PyInstaller ile exe'ye derlenir (saniyeler)

ONEMLI: Proje venv'i site-packages iceriyor ama standart kutuphaneyi
ICERMIYOR (o, sistemdeki Python'dan geliyor -- bu makinede Microsoft Store
surumu, ki yeniden dagitilamaz). Gomulu Python bu sorunu cozer.

Kullanim:
    python packaging/build_package.py                    # mevcut venv ile
    python packaging/build_package.py --venv C:\\cpu_venv  # CPU-only paket icin
    python packaging/build_package.py --name LungViewer-CPU
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

PYTHON_VERSION = "3.11.9"
EMBED_URL = (
    f"https://www.python.org/ftp/python/{PYTHON_VERSION}/"
    f"python-{PYTHON_VERSION}-embed-amd64.zip"
)

ROOT = Path(__file__).resolve().parent.parent

# Pakete girecek proje icerigi
INCLUDE_DIRS = ["src", "configs", "assets"]
INCLUDE_FILES = ["requirements.txt"]
MODEL_FILE = Path("outputs") / "checkpoints" / "best_model.pth"

# DIKKAT: burada "test"/"testing" gibi genel adlar KULLANILMAZ.
# Bir onceki surumde bunlar vardi ve torch.testing / numpy.testing gibi
# GERCEK alt modulleri sildi -> "ModuleNotFoundError: No module named
# 'torch.testing'". Sadece her yerde guvenle silinebilecekler burada.
# CPU varyantinda birlikte degistirilmesi gereken paketler: torchvision ve
# torchaudio, torch'un C++ ABI'sine derlenmis uzantilar iceriyor.
TORCH_PACKAGES = ("torch", "torchvision", "torchaudio")

PRUNE_NAMES = {"__pycache__"}

# Yalnizca site-packages KOKUNDE silinecekler (alt paketlerde ayni adli
# gercek moduller olabilir, oralara dokunulmaz).
PRUNE_TOP_LEVEL = {"pip", "wheel", "PyInstaller", "pyinstaller", "_pyinstaller_hooks_contrib"}


def log(message: str) -> None:
    print(f"[paket] {message}", flush=True)


def human(num_bytes: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if num_bytes < 1024:
            return f"{num_bytes:.1f} {unit}"
        num_bytes /= 1024
    return f"{num_bytes:.1f} TB"


def dir_size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def fetch_embedded_python(cache_dir: Path) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    archive = cache_dir / f"python-{PYTHON_VERSION}-embed-amd64.zip"
    if archive.exists():
        log(f"gomulu Python onbellekten: {archive.name}")
        return archive

    log(f"gomulu Python indiriliyor: {EMBED_URL}")
    urllib.request.urlretrieve(EMBED_URL, archive)
    return archive


def prune_site_packages(site_packages: Path) -> None:
    """Gereksiz dosyalari siler; kopyalama sonrasi calisir."""
    removed = 0

    for name in PRUNE_TOP_LEVEL:
        target = site_packages / name
        if target.is_dir():
            shutil.rmtree(target, ignore_errors=True)
            removed += 1

    for path in sorted(site_packages.rglob("*"), key=lambda p: -len(p.parts)):
        try:
            if path.is_dir() and path.name in PRUNE_NAMES:
                shutil.rmtree(path, ignore_errors=True)
                removed += 1
            elif path.is_file() and path.suffix in (".pyc", ".pyo"):
                path.unlink(missing_ok=True)
                removed += 1
        except OSError:
            pass
    log(f"{removed} gereksiz oge temizlendi")


def build_python_runtime(target: Path, source_venv: Path, cache_dir: Path) -> None:
    runtime = target / "python"
    runtime.mkdir(parents=True, exist_ok=True)

    archive = fetch_embedded_python(cache_dir)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(runtime)
    log("gomulu Python acildi")

    # ._pth: gomulu Python'un arama yolunu belirler.
    #   .              -> python/ klasoru
    #   Lib\site-packages -> kopyalanan paketler
    #   ..             -> UYGULAMA KOKU; "-m src.gui.app" bunun sayesinde bulunur
    #   import site    -> paketlerin .pth dosyalari islensin (torch, numpy sart)
    (runtime / f"python{PYTHON_VERSION[0]}{PYTHON_VERSION[2:4]}._pth").write_text(
        "python311.zip\n.\nLib\\site-packages\n..\nimport site\n",
        encoding="utf-8",
    )

    source_sp = source_venv / "Lib" / "site-packages"
    if not source_sp.is_dir():
        raise SystemExit(f"site-packages bulunamadi: {source_sp}")

    log(f"paketler kopyalaniyor ({human(dir_size(source_sp))}) -- bu birkac dakika surer")
    shutil.copytree(source_sp, runtime / "Lib" / "site-packages", dirs_exist_ok=True)
    prune_site_packages(runtime / "Lib" / "site-packages")


def verify_torch_stack(target: Path) -> None:
    """torch/torchvision ikilisinin gercekten uyumlu oldugunu dogrular.

    Surum uyusmazliginda import basarili olur ama derlenmis operatorler
    kayitli olmaz; hata ancak TotalSegmentator calisirken ortaya cikiyordu.
    """
    interpreter = target / "python" / "python.exe"
    check = (
        "import torch, torchvision;"
        "print('torch', torch.__version__, '| torchvision', torchvision.__version__);"
        "torch.ops.torchvision.nms;"     # ABI uyumsuzsa burada patlar
        "print('ABI UYUMLU')"
    )
    result = subprocess.run([str(interpreter), "-c", check],
                            capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=str(target))
    output = (result.stdout + result.stderr).strip()
    if result.returncode != 0 or "ABI UYUMLU" not in output:
        print(output[-1500:])
        raise SystemExit("torch/torchvision surumleri uyumsuz")
    log("dogrulama: " + " | ".join(output.splitlines()))


def swap_torch_cpu(target: Path, cache_dir: Path) -> None:
    """Paketteki CUDA'li torch'u CPU-only surumuyle degistirir.

    Neden: hastane/ofis bilgisayarlarinda NVIDIA karti yok. CUDA'li torch
    orada GPU kodunu zaten hic calistirmiyor, sadece ~4 GB yer kapliyor.
    CPU-only surum ayni hizda calisir (ikisi de ayni CPU cekirdeklerini
    kullanir); fark yalnizca GPU'lu makinelerde ortaya cikar.
    """
    site_packages = target / "python" / "Lib" / "site-packages"

    # torchvision/torchaudio, torch'un C++ ABI'sine derlenmis uzantilar icerir.
    # SADECE torch'u degistirmek "RuntimeError: operator torchvision::nms does
    # not exist" hatasina yol aciyordu -- ucu de birlikte degistirilmeli.
    before = sum(dir_size(site_packages / name)
                 for name in TORCH_PACKAGES if (site_packages / name).is_dir())
    log(f"CUDA'li torch ailesi kaldiriliyor ({human(before)})")
    for name in TORCH_PACKAGES:
        shutil.rmtree(site_packages / name, ignore_errors=True)
        for leftover in site_packages.glob(f"{name}-*.dist-info"):
            shutil.rmtree(leftover, ignore_errors=True)

    cache_dir.mkdir(parents=True, exist_ok=True)
    # Onceki indirmelerden kalan wheel'ler yanlis surumun secilmesine yol acabilir.
    for stale in cache_dir.glob("*.whl"):
        stale.unlink(missing_ok=True)

    log("CPU-only torch/torchvision/torchaudio indiriliyor")
    result = subprocess.run(
        [
            sys.executable, "-m", "pip", "download", *TORCH_PACKAGES,
            "--index-url", "https://download.pytorch.org/whl/cpu",
            "--no-deps", "--only-binary", ":all:",
            "-d", str(cache_dir),
        ],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if result.returncode != 0:
        print(result.stdout[-2000:])
        print(result.stderr[-2000:])
        raise SystemExit("CPU torch paketleri indirilemedi")

    for name in TORCH_PACKAGES:
        wheels = sorted(cache_dir.glob(f"{name}-[0-9]*.whl"))
        if not wheels:
            raise SystemExit(f"CPU wheel bulunamadi: {name}")
        log(f"aciliyor: {wheels[-1].name}")
        with zipfile.ZipFile(wheels[-1]) as zf:
            zf.extractall(site_packages)

    after = sum(dir_size(site_packages / name)
                for name in TORCH_PACKAGES if (site_packages / name).is_dir())
    log(f"torch ailesi: {human(before)} -> {human(after)}  (kazanc {human(before - after)})")

    verify_torch_stack(target)


def copy_project(target: Path) -> None:
    for name in INCLUDE_DIRS:
        source = ROOT / name
        if not source.is_dir():
            continue
        shutil.copytree(
            source, target / name, dirs_exist_ok=True,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        log(f"kopyalandi: {name}/")

    for name in INCLUDE_FILES:
        if (ROOT / name).is_file():
            shutil.copy2(ROOT / name, target / name)

    model_source = ROOT / MODEL_FILE
    model_target = target / MODEL_FILE
    model_target.parent.mkdir(parents=True, exist_ok=True)
    if model_source.is_file():
        shutil.copy2(model_source, model_target)
        log(f"model eklendi: {MODEL_FILE.name} ({human(model_source.stat().st_size)})")
    else:
        log(f"UYARI: model bulunamadi: {model_source}")

    # Uygulamanin yazacagi klasorler
    for sub in ("outputs/unity_export", "outputs/meshes_combined", "outputs/totalseg_temp"):
        (target / sub).mkdir(parents=True, exist_ok=True)


def build_launcher(target: Path, app_name: str) -> None:
    """Kucuk launcher'i exe'ye derler. Agir kutuphane icermedigi icin hizli."""
    work = target.parent / "_launcher_build"
    log("launcher derleniyor (PyInstaller)")

    command = [
        sys.executable, "-m", "PyInstaller",
        "--onefile", "--noconsole", "--clean",
        "--name", app_name,
        "--distpath", str(target),
        "--workpath", str(work),
        "--specpath", str(work),
    ]

    # Açılış ekranı: uygulama 30-60 sn'de açıldığı için kullanıcı bu süre
    # boyunca bir şey görmezse programın çöktüğünü sanıyor.
    icon = ROOT / "assets" / "vola.ico"
    if icon.is_file():
        command += ["--icon", str(icon)]

    splash = ROOT / "packaging" / "splash.png"
    if splash.is_file():
        command += ["--splash", str(splash)]

    command.append(str(ROOT / "packaging" / "launcher.py"))

    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if result.returncode != 0:
        print(result.stdout[-3000:])
        print(result.stderr[-3000:])
        raise SystemExit("launcher derlenemedi")

    shutil.rmtree(work, ignore_errors=True)
    log(f"launcher hazir: {app_name}.exe")


def write_readme(target: Path, app_name: str, cpu_only: bool) -> None:
    variant = "CPU (ekran karti gerektirmez)" if cpu_only else "GPU (NVIDIA CUDA)"
    (target / "OKUBENI.txt").write_text(
        f"""VOLA - AI & 3D Respiratory Simulation
=======================================

Surum: {variant}

CALISTIRMA
  {app_name}.exe dosyasina cift tiklayin. Kurulum gerekmez.

ILK CALISTIRMA
  "Detayli Sahne Olustur" ilk kez kullanildiginda TotalSegmentator model
  agirliklarini internetten indirir (~1-2 GB, tek seferlik). Bu adim icin
  internet baglantisi gerekir. Sonraki kullanimlarda cevrimdisi calisir.

KLASORLER
  python/    Uygulamanin kendi Python ortami -- SILMEYIN, TASIMAYIN
  src/       Uygulama kodu
  configs/   Ayarlar
  outputs/   Uretilen sahneler, mesh'ler ve raporlar

VR
  "VR'da Ac" butonu sahneyi sistem tarayicinizda acar. VR basligi
  bilgisayara bagli olmali (Quest Link, SteamVR vb.) ve tarayici
  Chrome/Edge olmali.

NOT
  Uygulama klasorunu oldugu gibi kopyalayin; icindeki klasorlerin
  yerlesimi degisirse baslatici calismaz.
""",
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="LungViewer dagitim paketi olusturur")
    parser.add_argument("--venv", default=str(ROOT / "venv"),
                        help="Paketlenecek sanal ortam (varsayilan: proje venv'i)")
    parser.add_argument("--name", default="VOLA", help="Uygulama/exe adi")
    parser.add_argument("--out", default=str(ROOT / "dist"), help="Cikti klasoru")
    parser.add_argument("--cpu", action="store_true",
                        help="CUDA'li torch'u CPU-only surumuyle degistir (GPU'suz makineler icin)")
    args = parser.parse_args()

    source_venv = Path(args.venv).resolve()
    target = Path(args.out).resolve() / args.name
    cache_dir = Path(args.out).resolve() / "_cache"

    if not source_venv.is_dir():
        raise SystemExit(f"venv bulunamadi: {source_venv}")

    log(f"kaynak venv : {source_venv}")
    log(f"hedef klasor: {target}")

    if target.exists():
        log("onceki paket siliniyor")
        shutil.rmtree(target, ignore_errors=True)
    target.mkdir(parents=True, exist_ok=True)

    build_python_runtime(target, source_venv, cache_dir)
    if args.cpu:
        swap_torch_cpu(target, cache_dir)
    copy_project(target)
    build_launcher(target, args.name)
    write_readme(target, args.name, args.cpu)

    log(f"BITTI -> {target}")
    log(f"toplam boyut: {human(dir_size(target))}")
    log(f"calistirmak icin: {target / (args.name + '.exe')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
