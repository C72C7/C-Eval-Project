"""模型下载（支持 hf-mirror / ModelScope 两条通路，带重试与完整性校验）。

本机实测：huggingface.co 与 hf-mirror.com 的 TLS 握手偶发超时，ModelScope 稳定，
因此脚本按顺序尝试多个源，成功即停。

用法：
    python scripts/download_model.py --repo Qwen/Qwen2.5-1.5B-Instruct --rev 989aa7980e4cf806f80c7fef2b1adb7bc71aa306
    python scripts/download_model.py --repo Qwen/Qwen2.5-1.5B-Instruct --dest models/Qwen2.5-1.5B-Instruct
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

FILES = [
    "config.json",
    "generation_config.json",
    "merges.txt",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
]


def try_urls(repo: str, rev: str) -> list[tuple[str, str]]:
    """返回 (描述, url模板) 列表，按优先级排列。"""
    urls = []
    # ModelScope: Qwen/Qwen2.5-1.5B-Instruct 同名仓库
    urls.append(("modelscope", f"https://www.modelscope.cn/models/{repo}/resolve/master/{{f}}"))
    # hf-mirror（含 hf.co）
    urls.append(("hf-mirror", f"https://hf-mirror.com/{repo}/resolve/{rev}/{{f}}"))
    urls.append(("huggingface", f"https://huggingface.co/{repo}/resolve/{rev}/{{f}}"))
    return urls


def head_ok(url: str, timeout: int = 20) -> int | None:
    try:
        r = urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=timeout)
        return int(r.headers.get("Content-Length") or 0) or None
    except Exception:  # noqa: BLE001
        return None


def download(url: str, dst: Path, expected: int | None = None, retries: int = 3) -> bool:
    tmp = dst.with_suffix(dst.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            got = 0
            with urllib.request.urlopen(url, timeout=120) as r, tmp.open("wb") as f:
                total = int(r.headers.get("Content-Length") or 0)
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
                    got += len(chunk)
                    if total:
                        pct = 100 * got / total
                        print(f"\r  {dst.name} {got/1e6:8.1f}MB / {total/1e6:8.1f}MB ({pct:5.1f}%)", end="", flush=True)
            print()
            if expected and got != expected:
                raise RuntimeError(f"size mismatch {got} != {expected}")
            tmp.replace(dst)
            return True
        except Exception as exc:  # noqa: BLE001
            print(f"\n  attempt {attempt}/{retries} failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            time.sleep(2 * attempt)
    return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--rev", default="989aa7980e4cf806f80c7fef2b1adb7bc71aa306")
    ap.add_argument("--dest", default="models/Qwen2.5-1.5B-Instruct")
    args = ap.parse_args()

    dest = ROOT / args.dest
    dest.mkdir(parents=True, exist_ok=True)
    sources = try_urls(args.repo, args.rev)
    manifest = {"repo": args.repo, "revision": args.rev, "source": None, "files": {}}

    for f in FILES:
        out = dest / f
        if out.exists() and out.stat().st_size > 0:
            print(f"skip {f} ({out.stat().st_size/1e6:.1f}MB, exists)")
            manifest["files"][f] = {"bytes": out.stat().st_size, "source": "cached"}
            continue
        size_ok = None
        done = False
        for name, tmpl in sources:
            url = tmpl.format(f=f)
            expected = head_ok(url) if f.endswith(".safetensors") else None
            print(f"[{f}] trying {name} ({url[:70]}...) expected={expected}")
            if download(url, out, expected):
                manifest["files"][f] = {"bytes": out.stat().st_size, "source": name}
                if manifest["source"] is None and f == "model.safetensors":
                    manifest["source"] = name
                done = True
                break
        if not done:
            print(f"FATAL: cannot download {f}", file=sys.stderr)
            sys.exit(1)

    (dest / "download_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("done ->", dest)


if __name__ == "__main__":
    main()
