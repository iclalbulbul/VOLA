#!/usr/bin/env bash
#
# VOLA — macOS ve Linux kurulum betigi
#
# Windows paketi (VOLA.exe) bu platformlarda CALISMAZ: icindeki tum derlenmis
# bilesenler (.pyd/.dll) Windows icindir. Bu betik, kaynak koddan calisan bir
# kurulum yapar.
#
# Kullanim:
#     bash packaging/install_unix.sh
#
# Betik su islemleri yapar:
#   1. Platformu ve uygun Python surumunu tespit eder
#   2. venv olusturur
#   3. Bagimliliklari kurar (torch icin platforma uygun kaynak secilir)
#   4. Kurulumu dogrular
#   5. "vola" baslatici betigini ve masaustu kisayolunu olusturur
#
# NOT: macOS'un varsayilan bash'i 3.2'dir; bu dosya bilerek bash 3.2 uyumlu
# yazilmistir (associative array, ${var,,} gibi bash 4+ ozellikleri yok).

set -euo pipefail

# --------------------------------------------------------------- yardimcilar

RED=''; GREEN=''; YELLOW=''; BLUE=''; BOLD=''; OFF=''
if [ -t 1 ]; then
    RED=$'\033[31m'; GREEN=$'\033[32m'; YELLOW=$'\033[33m'
    BLUE=$'\033[34m'; BOLD=$'\033[1m'; OFF=$'\033[0m'
fi

step()  { printf "\n%s==>%s %s%s%s\n" "$BLUE" "$OFF" "$BOLD" "$1" "$OFF"; }
ok()    { printf "    %s✓%s %s\n" "$GREEN" "$OFF" "$1"; }
warn()  { printf "    %s!%s %s\n" "$YELLOW" "$OFF" "$1"; }
die()   { printf "\n%sHATA:%s %s\n\n" "$RED" "$OFF" "$1" >&2; exit 1; }

# Proje kokunu betigin konumundan bul (nereden calistirilirsa calistirilsin)
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)
cd "$PROJECT_ROOT"

VENV="$PROJECT_ROOT/venv"

# ------------------------------------------------------------ 1. platform

step "Platform tespit ediliyor"

OS=$(uname -s)
ARCH=$(uname -m)

case "$OS" in
    Darwin) PLATFORM="macos" ;;
    Linux)  PLATFORM="linux" ;;
    *)      die "Desteklenmeyen isletim sistemi: $OS (yalnizca macOS ve Linux)" ;;
esac

ok "$OS / $ARCH"

# PyTorch, Intel Mac icin artik wheel yayinlamiyor (2.3 surumunden itibaren).
MAC_INTEL=0
if [ "$PLATFORM" = "macos" ] && [ "$ARCH" = "x86_64" ]; then
    MAC_INTEL=1
    warn "Intel Mac tespit edildi."
    warn "PyTorch 2.3+ Intel Mac icin wheel yayinlamiyor; torch 2.2.2 kurulacak."
    warn "Bu surumle MONAI/TotalSegmentator uyumu TEST EDILMEMISTIR."
fi

# --------------------------------------------------------------- 2. python

step "Python araniyor (3.10 - 3.12 arasi gerekir)"

find_python() {
    # Once belirli surumler, sonra genel python3 denenir
    for candidate in python3.12 python3.11 python3.10 python3 python; do
        if command -v "$candidate" >/dev/null 2>&1; then
            local version
            version=$("$candidate" -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null || echo "")
            case "$version" in
                3.10|3.11|3.12) echo "$candidate"; return 0 ;;
            esac
        fi
    done
    return 1
}

PYTHON=$(find_python) || {
    printf "\n%sUygun Python bulunamadi.%s Kurulum:\n\n" "$RED" "$OFF" >&2
    if [ "$PLATFORM" = "macos" ]; then
        printf "  brew install python@3.11\n\n" >&2
    else
        printf "  sudo apt install python3.11 python3.11-venv python3-pip   # Debian/Ubuntu\n" >&2
        printf "  sudo dnf install python3.11                               # Fedora\n\n" >&2
    fi
    exit 1
}

PY_VERSION=$("$PYTHON" -c 'import sys; print("%d.%d.%d" % sys.version_info[:3])')
ok "$PYTHON (surum $PY_VERSION)"

# ---------------------------------------------- 3. sistem kutuphaneleri (Linux)

if [ "$PLATFORM" = "linux" ]; then
    step "Qt sistem kutuphaneleri kontrol ediliyor"
    # PyQt5 wheel'i Qt'yi icerir ama bazi X11/OpenGL kutuphanelerini SISTEMDEN
    # bekler. Eksikse uygulama "could not load the Qt platform plugin xcb"
    # hatasiyla acilmaz -- bu Linux'ta en sik karsilasilan sorundur.
    MISSING=""
    for lib in libGL.so.1 libEGL.so.1 libxkbcommon-x11.so.0 libxcb-xinerama.so.0; do
        if ! (ldconfig -p 2>/dev/null | grep -q "$lib"); then
            MISSING="$MISSING $lib"
        fi
    done
    if [ -n "$MISSING" ]; then
        warn "Eksik olabilecek sistem kutuphaneleri:$MISSING"
        warn "Uygulama acilmazsa sunu calistirin:"
        printf "        sudo apt install -y libgl1 libegl1 libxkbcommon-x11-0 \\\\\n"
        printf "             libxcb-xinerama0 libxcb-icccm4 libxcb-image0 \\\\\n"
        printf "             libxcb-keysyms1 libxcb-randr0 libxcb-render-util0\n"
    else
        ok "Gerekli kutuphaneler mevcut"
    fi
fi

# ---------------------------------------------------------------- 4. venv

step "Sanal ortam hazirlaniyor"

if [ -d "$VENV" ]; then
    warn "Mevcut venv bulundu, yeniden kullaniliyor: $VENV"
else
    "$PYTHON" -m venv "$VENV" || die "venv olusturulamadi. Debian/Ubuntu'da: sudo apt install python3-venv"
    ok "Olusturuldu: $VENV"
fi

VPY="$VENV/bin/python"
[ -x "$VPY" ] || die "venv bozuk gorunuyor: $VPY bulunamadi"

"$VPY" -m pip install --upgrade pip setuptools wheel --quiet || die "pip guncellenemedi"
ok "pip guncel"

# ------------------------------------------------------------- 5. bagimliliklar

step "PyTorch kuruluyor"

# torch, platforma gore farkli kaynaktan gelmeli:
#   - Linux : varsayilan PyPI wheel'i CUDA icerir (~2.5 GB). GPU yoksa
#             CPU-only surum hem kucuk hem yeterli.
#   - Apple Silicon : PyPI wheel'i zaten MPS (GPU) destekli.
#   - Intel Mac : 2.3+ wheel yok, son destekli surum 2.2.2.
if [ "$MAC_INTEL" = "1" ]; then
    "$VPY" -m pip install "torch==2.2.2" "torchvision==0.17.2" \
        || die "PyTorch kurulamadi (Intel Mac)"
elif [ "$PLATFORM" = "macos" ]; then
    "$VPY" -m pip install torch torchvision || die "PyTorch kurulamadi"
else
    if command -v nvidia-smi >/dev/null 2>&1; then
        ok "NVIDIA surucusu bulundu, CUDA destekli surum kurulacak"
        "$VPY" -m pip install torch torchvision || die "PyTorch kurulamadi"
    else
        ok "NVIDIA surucusu yok, CPU-only surum kurulacak (cok daha kucuk)"
        "$VPY" -m pip install torch torchvision \
            --index-url https://download.pytorch.org/whl/cpu \
            || die "PyTorch (CPU) kurulamadi"
    fi
fi

TORCH_VERSION=$("$VPY" -c 'import torch; print(torch.__version__)')
ok "torch $TORCH_VERSION"

step "Diger bagimliliklar kuruluyor (birkac dakika surebilir)"

# requirements.txt icindeki torch satirini atliyoruz; yukarida platforma
# uygun surumu zaten kurduk ve ustune yazilmasini istemiyoruz.
grep -vE '^\s*(torch|torchvision|torchaudio)\b' requirements.txt > /tmp/vola_reqs.txt
"$VPY" -m pip install -r /tmp/vola_reqs.txt || die "Bagimliliklar kurulamadi"
rm -f /tmp/vola_reqs.txt

"$VPY" -m pip install TotalSegmentator || die "TotalSegmentator kurulamadi"
ok "Tum bagimliliklar kuruldu"

# ------------------------------------------------------------- 6. dogrulama

step "Kurulum dogrulaniyor"

"$VPY" - <<'PYCHECK' || die "Dogrulama basarisiz — yukaridaki hataya bakin"
import sys

modules = [
    ("numpy", None), ("scipy", None), ("torch", "__version__"),
    ("torchvision", "__version__"), ("monai", "__version__"),
    ("nibabel", None), ("SimpleITK", None), ("dicom2nifti", None),
    ("skimage", None), ("pyvista", None), ("trimesh", None),
    ("yaml", None), ("PyQt5.QtWidgets", None),
    ("PyQt5.QtWebEngineWidgets", None), ("totalsegmentator", None),
]

failed = []
for name, attr in modules:
    try:
        m = __import__(name, fromlist=["_"])
        extra = ""
        if attr and hasattr(m, attr):
            extra = " " + str(getattr(m, attr))
        print("    ok   %s%s" % (name, extra))
    except Exception as exc:
        failed.append((name, exc))
        print("    HATA %s -> %s: %s" % (name, type(exc).__name__, exc))

# torchvision'in derlenmis operatorleri torch ABI'sine bagli; surum uyusmazsa
# import basarili olur ama operator kayitli olmaz (Windows'ta bu hata cikmisti).
try:
    import torch
    torch.ops.torchvision.nms
    print("    ok   torch/torchvision ABI uyumlu")
except Exception as exc:
    failed.append(("torchvision ABI", exc))
    print("    HATA torch/torchvision ABI uyumsuz -> %s" % exc)

if failed:
    print("\n%d bilesen yuklenemedi." % len(failed))
    sys.exit(1)
print("\nTum bilesenler calisiyor.")
PYCHECK

ok "Dogrulama gecti"

# ------------------------------------------------------------ 7. baslatici

step "Baslatici olusturuluyor"

LAUNCHER="$PROJECT_ROOT/vola"
cat > "$LAUNCHER" <<LAUNCH
#!/usr/bin/env bash
# VOLA baslaticisi — kurulum betigi tarafindan olusturuldu
cd "$PROJECT_ROOT"
exec "$VENV/bin/python" -m src.gui.app "\$@"
LAUNCH
chmod +x "$LAUNCHER"
ok "$LAUNCHER"

if [ "$PLATFORM" = "linux" ]; then
    DESKTOP_DIR="$HOME/.local/share/applications"
    mkdir -p "$DESKTOP_DIR"
    ICON="$PROJECT_ROOT/assets/vola_icon.png"
    cat > "$DESKTOP_DIR/vola.desktop" <<DESKTOP
[Desktop Entry]
Type=Application
Name=VOLA
Comment=Akciger BT tumor analizi ve 3B gorsellestirme
Exec=$LAUNCHER
Icon=$ICON
Terminal=false
Categories=Science;MedicalSoftware;
DESKTOP
    chmod +x "$DESKTOP_DIR/vola.desktop"
    ok "Uygulama menusune eklendi"
else
    # macOS'ta cift tiklanabilir .command dosyasi
    COMMAND_FILE="$PROJECT_ROOT/VOLA.command"
    cat > "$COMMAND_FILE" <<COMMANDFILE
#!/usr/bin/env bash
cd "$PROJECT_ROOT"
exec "$VENV/bin/python" -m src.gui.app
COMMANDFILE
    chmod +x "$COMMAND_FILE"
    ok "$COMMAND_FILE (cift tiklanabilir)"
fi

# ---------------------------------------------------------------- ozet

printf "\n%s%sKurulum tamamlandi.%s\n\n" "$GREEN" "$BOLD" "$OFF"
printf "Calistirmak icin:\n"
printf "    %s./vola%s\n" "$BOLD" "$OFF"
if [ "$PLATFORM" = "macos" ]; then
    printf "  veya Finder'da %sVOLA.command%s dosyasina cift tiklayin\n" "$BOLD" "$OFF"
else
    printf "  veya uygulama menusunden %sVOLA%s\n" "$BOLD" "$OFF"
fi
printf "\n%sIlk analizde%s TotalSegmentator model agirliklarini indirir (~1,6 GB).\n" "$BOLD" "$OFF"
printf "Bu tek seferliktir ve internet baglantisi gerektirir.\n\n"
