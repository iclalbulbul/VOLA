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

import ctypes
import os
import subprocess
import sys
import time

# app.py'deki QMainWindow basligi ile AYNI olmali; acilis ekranini ne zaman
# kapatacagimizi bu pencereyi arayarak anliyoruz.
WINDOW_TITLE = "Akciğer BT — Otonom Tümör Tespiti ve 3B Görselleştirme"

# Torch + Qt yuklemesi yavas; bu sureden sonra pencereyi beklemeyi birakiyoruz
# (acilis ekrani sonsuza kadar ekranda kalmasin).
SPLASH_TIMEOUT_SECONDS = 180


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
        close_splash()
        return fail(f"Uygulama başlatılamadı:\n{error}")

    # Uygulamanın açılması 30-60 saniye sürüyor (torch + Qt). Bu süre boyunca
    # ekranda hiçbir şey olmayınca kullanıcı programın çöktüğünü sanıyordu;
    # açılış ekranını ancak ANA PENCERE gerçekten belirince kapatıyoruz.
    wait_for_window(process)
    close_splash()

    return process.wait()


def wait_for_window(process) -> None:
    """Ana pencere görünene ya da süre dolana kadar bekler."""
    deadline = time.monotonic() + SPLASH_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        if process.poll() is not None:
            return                                  # süreç erken bitti
        try:
            if ctypes.windll.user32.FindWindowW(None, WINDOW_TITLE):
                return
        except Exception:
            return
        time.sleep(0.4)


def close_splash() -> None:
    """PyInstaller açılış ekranını kapatır (yalnızca derlenmiş exe'de vardır)."""
    try:
        import pyi_splash

        pyi_splash.close()
    except Exception:
        pass


if __name__ == "__main__":
    raise SystemExit(main())
