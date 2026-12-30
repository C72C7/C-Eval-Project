"""离线式 wheel 安装器（本机 pypi.org 被拦，用阿里云镜像 + 手动解压）。

python scripts/install_wheels.py --site-packages <dir> --packages numpy pyarrow torch ...
"""
from __future__ import annotations

import argparse
import html as H
import os
import re
import sys
import time
import urllib.parse
import urllib.request
import zipfile

ALIYUN = "https://mirrors.aliyun.com/pypi/simple/"
PY_MINOR = 13


def index_url(pkg: str) -> str:
    return f"{ALIYUN}{pkg}/"


def list_wheels(pkg: str) -> list[tuple[str, str]]:
    """返回 [(abs_url, filename)]。"""
    idx = index_url(pkg)
    page = urllib.request.urlopen(idx, timeout=60).read().decode("utf-8", "ignore")
    out = []
    for raw in re.findall(r'href="([^"]+)"', page):
        u = H.unescape(raw)
        fn = u.split("/")[-1].split("#")[0]
        if not fn.endswith(".whl"):
            continue
        out.append((urllib.parse.urljoin(idx, u), fn))
    return out


def version_key(fn: str) -> tuple:
    m = re.match(r"^[^-]+-(\d[^-]*)-", fn)
    return tuple(int(x) for x in re.findall(r"\d+", m.group(1))) if m else (-1,)


def is_compatible(fn: str, minor: int = PY_MINOR) -> bool:
    """只判断平台标签；abi3 支持 <= minor。默认排除预发布版本。"""
    if not fn.endswith(".whl"):
        return False
    parts = fn[:-4].split("-")
    if len(parts) < 5:
        return False
    # 包版本号本身是预发布（如 0.8.0.dev0 / 1.0.0rc1）时排除
    if re.search(r"\.(dev|a|b|rc|post)\d", parts[1]):
        return False
    pytag, abitag, plat = parts[-3], parts[-2], parts[-1]
    if plat == "any" and abitag == "none" and (
        pytag.startswith("py3") or pytag == "py2.py3"
    ):
        return True
    if plat != "win_amd64":
        return False
    if abitag == "abi3":
        m = re.match(r"cp3(\d+)", pytag)
        return bool(m) and int(m.group(1)) <= minor
    return pytag == f"cp3{minor}" and abitag == f"cp3{minor}"


def install_pkg(pkg: str, sp: str, wh_dir: str, index: str | None = None) -> str | None:
    try:
        wheels = list_wheels(pkg)
    except Exception as exc:  # noqa: BLE001
        print(f"!! index fail {pkg}: {exc}")
        return None
    cands = [(u, fn) for u, fn in wheels if is_compatible(fn)]
    if not cands:
        return None
    u, fn = max(cands, key=lambda x: version_key(x[1]))
    dst = os.path.join(wh_dir, fn)
    for attempt in range(4):
        try:
            if not (os.path.exists(dst) and _valid_zip(dst)):
                data = urllib.request.urlopen(u, timeout=900).read()
                if len(data) < 1000:
                    raise RuntimeError("short download")
                open(dst, "wb").write(data)
            with zipfile.ZipFile(dst) as z:
                z.extractall(sp)
            return fn
        except Exception as exc:  # noqa: BLE001
            print(f"   retry {pkg} ({type(exc).__name__})")
            if os.path.exists(dst):
                os.remove(dst)
            time.sleep(2)
    return None


def _valid_zip(path: str) -> bool:
    try:
        with zipfile.ZipFile(path) as z:
            return z.testzip() is None
    except Exception:  # noqa: BLE001
        return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--site-packages", required=True)
    ap.add_argument("--wheelhouse", default=None)
    ap.add_argument("--packages", nargs="+", required=True)
    args = ap.parse_args()
    sp = args.site_packages
    wh = args.wheelhouse or os.path.join(os.path.dirname(os.path.dirname(sp)), "wheelhouse")
    os.makedirs(sp, exist_ok=True)
    os.makedirs(wh, exist_ok=True)
    missing = []
    for p in args.packages:
        got = install_pkg(p, sp, wh)
        if got:
            print("ok", got)
        else:
            missing.append(p)
    if missing:
        print("MISSING:", missing, file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
