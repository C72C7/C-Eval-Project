"""补全数据版本留证：
1. data/raw/ceval/manifest.json —— 每个 parquet 文件的 sha256、字节数、来源
2. data/subset/fewshot_examples.jsonl —— 少样本提示中用到的示例内容（含来源与参考答案）

用法：py313\\python.exe scripts/make_manifests.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

RAW = ROOT / "data" / "raw" / "ceval"
SUBSET = ROOT / "data" / "subset" / "subset_v1.jsonl"
K_MAX = 3  # B2 用 3-shot，取前 3 条即可覆盖 B1/B2


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main() -> None:
    # ---------- 1. 原始数据 manifest ----------
    subset_rows = [json.loads(x) for x in SUBSET.read_text(encoding="utf-8").splitlines() if x.strip()]
    subjects = sorted({r["subject"] for r in subset_rows})
    files = []
    for subj in subjects:
        for split in ("dev", "val", "test"):
            p = RAW / subj / f"{split}-00000-of-00001.parquet"
            if not p.exists():
                continue
            files.append(
                {
                    "subject": subj,
                    "split": split,
                    "path": str(p.relative_to(ROOT)).replace("\\", "/"),
                    "bytes": p.stat().st_size,
                    "sha256": sha(p),
                }
            )
    manifest = {
        "repo": "ceval/ceval-exam",
        "revision": "main",
        "download_endpoint": "https://hf-mirror.com/datasets/ceval/ceval-exam/resolve/main/<subject>/<split>-00000-of-00001.parquet",
        "note": "官方 README 的 ceval-exam.zip 直链已 404，改用 HF 仓库 parquet 文件",
        "n_files": len(files),
        "files": files,
        "subset": {
            "path": "data/subset/subset_v1.jsonl",
            "n_items": len(subset_rows),
            "sha256": sha(SUBSET),
        },
    }
    out = RAW / "manifest.json"
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {out} ({len(files)} files)")

    # ---------- 2. 少样本示例留证 ----------
    import pyarrow.parquet as pq

    lines = []
    for subj in subjects:
        p = RAW / subj / "dev-00000-of-00001.parquet"
        if not p.exists():
            continue
        tbl = pq.read_table(p).to_pylist()
        for i, r in enumerate(tbl[:K_MAX]):
            lines.append(
                {
                    "subject": subj,
                    "used_as_shot_index": i,
                    "source": f"data/raw/ceval/{subj}/dev-00000-of-00001.parquet",
                    "source_split": "dev",
                    "id": r["id"],
                    "question": r["question"],
                    "A": r["A"],
                    "B": r["B"],
                    "C": r["C"],
                    "D": r["D"],
                    "answer": r["answer"],
                    "note": "示例来自 dev split，不属于本组 200 题评测子集，因此不构成答案泄漏",
                }
            )
    out2 = ROOT / "data" / "subset" / "fewshot_examples.jsonl"
    out2.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines), encoding="utf-8")
    print(f"wrote {out2} ({len(lines)} examples, {len(subjects)} subjects x up to {K_MAX})")

    # ---------- 3. 泄漏自检 ----------
    examples = [json.loads(x) for x in out2.read_text(encoding="utf-8").splitlines() if x.strip()]
    eval_questions = {r["question"] for r in subset_rows}
    leaked = [e for e in examples if e["question"] in eval_questions]
    print(f"leak check: {len(leaked)} examples appear in the eval subset (should be 0)")
    if leaked:
        sys.exit(1)


if __name__ == "__main__":
    main()
