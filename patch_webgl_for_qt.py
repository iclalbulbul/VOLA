"""Unity WebGL framework.js dosyasini QtWebEngine (Chromium 83) ile uyumlu hale getirir.

Unity 6'nin urettigi framework.js, mantiksal atama operatorlerini (`||=`, `&&=`, `??=`)
kullanir. Bunlar Chromium 85+ gerektirir; PyQt5'in acik kaynak surumu Chromium 83'te
kilitli oldugu icin dosya "corrupt" gibi gorunur ve SyntaxError firlatir.

Bu betik operatorleri esdeger eski sozdizimine cevirir:
    a ||= b   ->   (a || (a = (b)))
    a &&= b   ->   (a && (a = (b)))
    a ??= b   ->   (a ?? (a = (b)))

Idempotenttir: yamali bir dosyada tekrar calistirmak zararsizdir.

Kullanim:
    python patch_webgl_for_qt.py unity_webgl_build/Build/unity_webgl_build.framework.js
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

OPERATORS = {"||=": "||", "&&=": "&&", "??=": "??"}

# Unity sahnesindeki GameObject'in adi. SendMessage script adini DEGIL
# GameObject adini ister; yanlis ad sessizce hicbir sey yapmaz.
UNITY_GAMEOBJECT = "LungModelLoader"
UNITY_METHOD = "LoadSceneFromUrl"

BRIDGE_BEGIN = "<!-- LungViewer koprusu: baslangic -->"
BRIDGE_END = "<!-- LungViewer koprusu: bitis -->"

# Chromium 83 uyumlu olmak zorunda: `?.`, `??`, `||=` ve benzeri yeni sozdizimi yok.
BRIDGE_SCRIPT = f"""{BRIDGE_BEGIN}
    <script>
      // Python arayuzu sahneyi yeniden uretince burayi cagirir.
      // Unity instance'i henuz hazir degilse adres beklemeye alinir.
      (function () {{
        var pending = null;
        var timer = null;

        function flush() {{
          if (!window.unityInstance || pending === null) {{ return false; }}
          window.unityInstance.SendMessage(
            "{UNITY_GAMEOBJECT}", "{UNITY_METHOD}", pending
          );
          pending = null;
          return true;
        }}

        window.loadLungScene = function (url) {{
          pending = url;
          if (flush() || timer !== null) {{ return; }}
          timer = setInterval(function () {{
            if (flush()) {{ clearInterval(timer); timer = null; }}
          }}, 250);
        }};
      }})();
    </script>
{BRIDGE_END}"""

_IDENT = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_$")
_REGEX_ALLOWED_BEFORE = set("(,=:[!&|?{};+-*/%~^<>") | {""}
_KEYWORDS_BEFORE_REGEX = {"return", "typeof", "instanceof", "in", "of", "new", "delete", "void", "case", "do", "else", "yield"}


def _scan_tokens(src: str):
    """Kaynagi tarar; kod disi bolgeleri (string/template/regex/yorum) atlar.

    Kod icinde karsilasilan her operator icin (indeks, operator) uretir.
    """
    i = 0
    n = len(src)
    last_code_char = ""
    last_word = ""
    while i < n:
        c = src[i]

        if c in "\"'":
            quote = c
            i += 1
            while i < n:
                if src[i] == "\\":
                    i += 2
                    continue
                if src[i] == quote:
                    i += 1
                    break
                i += 1
            last_code_char, last_word = quote, ""
            continue

        if c == "`":
            # Template literal: ${...} icindeki kod da atlanir (ic ice olabilir).
            i += 1
            depth = 0
            while i < n:
                if src[i] == "\\":
                    i += 2
                    continue
                if depth == 0 and src[i] == "`":
                    i += 1
                    break
                if src[i] == "$" and i + 1 < n and src[i + 1] == "{":
                    depth += 1
                    i += 2
                    continue
                if depth > 0 and src[i] == "}":
                    depth -= 1
                i += 1
            last_code_char, last_word = "`", ""
            continue

        if c == "/" and i + 1 < n and src[i + 1] == "/":
            while i < n and src[i] != "\n":
                i += 1
            continue

        if c == "/" and i + 1 < n and src[i + 1] == "*":
            end = src.find("*/", i + 2)
            i = n if end == -1 else end + 2
            continue

        if c == "/" and (last_code_char in _REGEX_ALLOWED_BEFORE or last_word in _KEYWORDS_BEFORE_REGEX):
            i += 1
            in_class = False
            while i < n:
                if src[i] == "\\":
                    i += 2
                    continue
                if src[i] == "[":
                    in_class = True
                elif src[i] == "]":
                    in_class = False
                elif src[i] == "/" and not in_class:
                    i += 1
                    break
                elif src[i] == "\n":
                    break
                i += 1
            while i < n and src[i] in _IDENT:
                i += 1
            last_code_char, last_word = "/", ""
            continue

        op = src[i : i + 3]
        if op in OPERATORS:
            yield i, op
            i += 3
            last_code_char, last_word = "=", ""
            continue

        if c in _IDENT:
            start = i
            while i < n and src[i] in _IDENT:
                i += 1
            last_word = src[start:i]
            last_code_char = src[i - 1]
            continue

        if not c.isspace():
            last_code_char, last_word = c, ""
        i += 1


def _lhs_start(src: str, op_index: int) -> int:
    """Operatorden geriye dogru tarayarak atama hedefinin baslangic indeksini bulur."""
    i = op_index - 1
    while i >= 0 and src[i].isspace():
        i -= 1
    end = i + 1

    while i >= 0:
        if src[i] == "]":
            # a[b] -- koseli parantez grubunu atla, taban ifade solda devam ediyor
            depth = 0
            while i >= 0:
                if src[i] == "]":
                    depth += 1
                elif src[i] == "[":
                    depth -= 1
                    if depth == 0:
                        break
                i -= 1
            i -= 1
            while i >= 0 and src[i].isspace():
                i -= 1
            continue

        if src[i] not in _IDENT:
            break

        while i >= 0 and src[i] in _IDENT:
            i -= 1

        j = i
        while j >= 0 and src[j].isspace():
            j -= 1
        if j >= 0 and src[j] == "." and not (j >= 1 and src[j - 1] == "."):
            i = j - 1
            while i >= 0 and src[i].isspace():
                i -= 1
            continue
        break

    start = i + 1
    while start < end and src[start].isspace():
        start += 1
    return start


def _rhs_end(src: str, start: int) -> int:
    """Atamanin sag tarafinin bittigi indeksi bulur (bu indeks dahil degil)."""
    i = start
    n = len(src)
    depth = 0
    ternary = 0
    while i < n:
        c = src[i]

        if c in "\"'":
            quote = c
            i += 1
            while i < n:
                if src[i] == "\\":
                    i += 2
                    continue
                if src[i] == quote:
                    break
                i += 1
            i += 1
            continue

        if c == "`":
            i += 1
            tdepth = 0
            while i < n:
                if src[i] == "\\":
                    i += 2
                    continue
                if tdepth == 0 and src[i] == "`":
                    break
                if src[i] == "$" and i + 1 < n and src[i + 1] == "{":
                    tdepth += 1
                    i += 2
                    continue
                if tdepth > 0 and src[i] == "}":
                    tdepth -= 1
                i += 1
            i += 1
            continue

        if c in "([{":
            depth += 1
        elif c in ")]}":
            if depth == 0:
                return i
            depth -= 1
        elif depth == 0:
            if c == "?":
                nxt = src[i + 1 : i + 2]
                if nxt in ("?", "."):
                    i += 2
                    continue
                ternary += 1
            elif c == ":":
                if ternary == 0:
                    return i
                ternary -= 1
            elif c in ",;" and ternary == 0:
                return i
        i += 1
    return n


def patch_source(src: str) -> tuple[str, int]:
    """Kaynak metni yamalar; (yeni_metin, degistirilen_operator_sayisi) dondurur."""
    hits = list(_scan_tokens(src))
    if not hits:
        return src, 0

    out = src
    # Sagdan sola islenir; boylece onceki indeksler gecerli kalir.
    for op_index, op in reversed(hits):
        lhs_start = _lhs_start(out, op_index)
        lhs = out[lhs_start:op_index].strip()
        rhs_start = op_index + 3
        while rhs_start < len(out) and out[rhs_start].isspace():
            rhs_start += 1
        rhs_end = _rhs_end(out, rhs_start)
        rhs = out[rhs_start:rhs_end]
        replacement = f"({lhs} {OPERATORS[op]} ({lhs} = ({rhs})))"
        out = out[:lhs_start] + replacement + out[rhs_end:]

    return out, len(hits)


def patch_file(path: str | Path) -> int:
    """Dosyayi yerinde yamalar, degistirilen operator sayisini dondurur."""
    path = Path(path)
    src = path.read_text(encoding="utf-8", errors="strict")
    patched, count = patch_source(src)
    if count:
        path.write_text(patched, encoding="utf-8")
    return count


def patch_build_dir(build_root: str | Path) -> int:
    """unity_webgl_build klasorundeki tum *.framework.js dosyalarini yamalar."""
    build_root = Path(build_root)
    candidates = list(build_root.glob("Build/*.framework.js"))
    if not candidates:
        candidates = list(build_root.glob("*.framework.js"))
    total = 0
    for js in candidates:
        total += patch_file(js)
    return total


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2

    target = Path(argv[1])
    if not target.exists():
        print(f"[HATA] Bulunamadi: {target}")
        return 1

    count = patch_build_dir(target) if target.is_dir() else patch_file(target)

    if count:
        print(f"[OK] {count} mantiksal atama operatoru donusturuldu: {target}")
    else:
        print(f"[OK] Yama zaten uygulanmis, degisiklik yok: {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
