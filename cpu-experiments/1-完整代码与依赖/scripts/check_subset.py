"""子集健康检查：长度分布、学科配额、去重、纯 ASCII 选项的统计。

在模型下载完成前即可运行（只需要子集 jsonl 与 pyarrow）。
"""
from __future__ import annotations

import json
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    p = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data/subset/subset_v1.jsonl"
    rows = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]

    lens = [len(r["question"]) for r in rows]
    lens_full = [len(r["question"]) + sum(len(r[k]) for k in "ABCD") for r in rows]
    print(f"n = {len(rows)}")
    print(f"question chars: min={min(lens)} p50={statistics.median(lens):.0f} max={max(lens)} mean={statistics.mean(lens):.1f}")
    print(f"full prompt chars: min={min(lens_full)} p50={statistics.median(lens_full):.0f} max={max(lens_full)} mean={statistics.mean(lens_full):.1f}")

    c = Counter(r["subject"] for r in rows)
    print("\nper subject:")
    for k, v in sorted(c.items()):
        print(f"  {k:38s} {v:3d}  ({'OK' if v >= 20 else 'TOO FEW'})")
    print("\ncategories:", dict(Counter(r["category"] for r in rows)))

    gold = Counter(r["answer"] for r in rows)
    print("\ngold label distribution:", dict(sorted(gold.items())))

    qids = [r["qid"] for r in rows]
    print(f"\nduplicate qids: {len(qids) - len(set(qids))}")
    qtexts = [r["question"] for r in rows]
    print(f"duplicate question texts: {len(qtexts) - len(set(qtexts))}")

    # 选项都很短 / 纯数字的题（对 0.5B 之类的模型题型偏差，记录即可，不剔除）
    short = sum(1 for r in rows if all(len(r[k]) <= 4 for k in "ABCD"))
    print(f"\nitems whose all options <=4 chars: {short}")

    assert len(rows) >= 200, "子集必须 ≥200 题"
    assert all(v >= 20 for v in c.values()), "每个学科必须 ≥20 题"
    assert len(c) >= 5, "至少 5 个学科"
    print("\nASSERTIONS PASSED")


if __name__ == "__main__":
    main()
