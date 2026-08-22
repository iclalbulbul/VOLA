"""LungViewer başlatıcısı.

Bu dosya PyInstaller ile KÜÇÜK bir .exe'ye derlenir (saniyeler sürer).
Ağır kütüphaneleri (torch, PyQt5, MONAI...) exe'ye gömmeye çalışmıyoruz --
o yaklaşım "Looking for dynamic libraries" adımında saatlerce takılıyordu.

Bunun yerine exe, yanındaki taşınabilir Python'u çağırır:

    LungViewer/
      LungViewer.exe      <- bu dosya
      python/pythonw.exe  <- gömülü (embeddable) Python + tüm paketler
      src/ configs/ outputs/
"""

import os
import subprocess
import sys


def app_dir() -> str:
    """exe'nin (veya betiğin) bulunduğu klasör."""
    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.abspath(__file__))


def fail(message: str) -> int:
    """Konsol olmadan çalıştığımız için hatayı pencerede gösteriyoruz."""
    try:
        import ctypes

        ctypes.windll.user32.MessageBoxW(0, message, "LungViewer", 0x10)
    except Exception:
        print(message)
    return 1


def main() -> int:
    root = app_dir()

    # pythonw.exe konsol penceresi açmaz; yoksa python.exe'ye düşeriz.
    for name in ("pythonw.exe", "python.exe"):
        interpreter = os.path.join(root, "python", name)
        if os.path.exists(interpreter):
            break
    else:
        return fail(
            "Python çalışma ortamı bulunamadı.\n\n"
            f"Beklenen konum: {os.path.join(root, 'python')}\n\n"
            "Uygulama klasörünü olduğu gibi kopyaladığınızdan emin olun."
        )

    if not os.path.exists(os.path.join(root, "src", "gui", "app.py")):
        return fail(f"Uygulama dosyaları bulunamadı:\n{root}")

    # Çalışma dizini uygulama kökü olmalı: config, model ve outputs yolları
    # BASE_DIR üzerinden buna göre çözülüyor.
    try:
        process = subprocess.Popen(
            [interpreter, "-m", "src.gui.app"],
            cwd=root,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except Exception as error:
        return fail(f"Uygulama başlatılamadı:\n{error}")

    return process.wait()


if __name__ == "__main__":
    raise SystemExit(main())
