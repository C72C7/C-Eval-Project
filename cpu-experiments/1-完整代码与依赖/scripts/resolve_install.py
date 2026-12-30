"""递归依赖解析 + 安装（读 wheel METADATA 的 Requires-Dist，自动补齐）。

用法：
    python scripts/resolve_install.py --site-packages <sp> --wheelhouse <wh> \
        --roots torch transformers accelerate numpy pyarrow jinja2 markupsafe
"""
from __future__ import annotations

import argparse
import email.parser
import os
import re
import sys
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import install_wheels as IW  # noqa: E402

SKIP = {"python", "torchvision", "torchaudio", "triton", "intel-openmp", "mkl"}


def parse_req(spec: str) -> tuple[str, str | None, str]:
    spec = spec.strip()
    head, _, marker = spec.partition(";")
    head = head.strip()
    if not head:
        return "", None, ""
    m = re.match(r"^([A-Za-z0-9_.\-]+)\s*(?:\[[^\]]*\])?\s*(.*)$", head)
    if not m:
        return "", None, marker
    name = m.group(1)
    rest = m.group(2).strip()
    mm = re.match(r"^==\s*([\w.\-]+)", rest)
    return name, (mm.group(1) if mm else None), marker.strip()


MARKER_ENV = {
    "sys_platform": "win32",
    "platform_system": "Windows",
    "os_name": "nt",
    "platform_machine": "AMD64",
    "python_version": "3.13",
    "python_full_version": "3.13.7",
    "implementation_name": "cpython",
    "platform_python_implementation": "CPython",
    "extra": "",
    "implementation_version": "3.13.7",
}


def marker_ok(marker: str) -> bool:
    if not marker:
        return True
    m = marker.replace("(", " ").replace(")", " ")
    m = re.sub(r"\s+and\s+", " AND ", m)
    m = re.sub(r"\s+or\s+", " OR ", m)
    groups = [g.strip() for g in m.split(" OR ")]
    for g in groups:
        if all(_atom_ok(a.strip()) for a in g.split(" AND ") if a.strip()):
            return True
    return False


def _atom_ok(atom: str) -> bool:
    mm = re.match(r"^([\w.]+)\s*(==|!=|>=|<=|>|<|in|not in)\s*['\"]([^'\"]*)['\"]$", atom)
    if not mm:
        # 无法解析的表达式：保守地当作"不适用"（多为平台专属 extras）
        return False
    key, op, val = mm.group(1), mm.group(2), mm.group(3)
    cur = MARKER_ENV.get(key, "")
    try:
        v = lambda x: tuple(int(i) for i in x.split("."))  # noqa: E731
        if op == "==":
            return cur == val
        if op == "!=":
            return cur != val
        if op == ">=":
            return v(cur) >= v(val)
        if op == "<=":
            return v(cur) <= v(val)
        if op == ">":
            return v(cur) > v(val)
        if op == "<":
            return v(cur) < v(val)
        if op == "in":
            return cur in val
        if op == "not in":
            return cur not in val
    except Exception:  # noqa: BLE001
        return False
    return False


def wheel_meta(path: str) -> tuple[str, str, list[str]]:
    with zipfile.ZipFile(path) as z:
        for n in z.namelist():
            if n.endswith(".dist-info/METADATA"):
                raw = z.read(n).decode("utf-8", "ignore")
                msg = email.parser.Parser().parsestr(raw)
                return msg.get("Name", ""), msg.get("Version", ""), msg.get_all("Requires-Dist") or []
    return "", "", []


def norm(n: str) -> str:
    return n.lower().replace("_", "-")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--site-packages", required=True)
    ap.add_argument("--wheelhouse", required=True)
    ap.add_argument("--roots", nargs="+", required=True)
    args = ap.parse_args()

    sp, wh = args.site_packages, args.wheelhouse
    os.makedirs(sp, exist_ok=True)
    os.makedirs(wh, exist_ok=True)

    queue = list(args.roots)
    done: dict[str, str] = {}
    failed: list[str] = []
    while queue:
        pkg = queue.pop(0)
        key = norm(pkg)
        if key in done or key in {norm(f) for f in failed} or key in SKIP:
            continue
        fn = IW.install_pkg(pkg, sp, wh)
        if not fn:
            failed.append(pkg)
            print(f"!! cannot resolve {pkg}")
            continue
        done[key] = fn
        print(f"ok {fn}")
        path = os.path.join(wh, fn)
        try:
            name, ver, reqs = wheel_meta(path)
        except Exception:  # noqa: BLE001
            continue
        for r in reqs:
            rname, rver, rmarker = parse_req(r)
            if not rname or norm(rname) in SKIP:
                continue
            if not marker_ok(rmarker):
                continue
            queue.append(rname)

    print(f"\ninstalled {len(done)} packages; failed={failed}")


if __name__ == "__main__":
    main()
