"""对比分析：生成改对/改错、McNemar 检验、学科分解等分析结果。

用法：python scripts/compare.py [--base P0_baseline] [--against A B C ...]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs"


def load(exp: str):
    p = RUNS / exp / "summary.json"
    i = RUNS / exp / "items.jsonl"
    if not p.exists():
        return None, None
    s = json.loads(p.read_text(encoding="utf-8"))
    rows = [json.loads(x) for x in i.read_text(encoding="utf-8").splitlines() if x.strip()]
    return s, rows


def pred(r):
    return r.get("final_pred", r.get("pred"))


def mcnemar_exact(b: int, c: int) -> float:
    """配对 McNemar 精确检验（双尾二项）。b=改对, c=改错。"""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n) * 2
    return min(1.0, p)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="P0_baseline")
    args = ap.parse_args()

    base_s, base_rows = load(args.base)
    if base_s is None:
        print(f"找不到基线 {args.base}")
        return
    base_map = {r["qid"]: r for r in base_rows}

    lines = ["# 改进效果对比分析（自动生成）\n", f"基线：`{args.base}`，准确率 **{base_s['accuracy']*100:.2f}%**\n"]
    lines.append("| 实验 | 准确率 | Δ(pp) | 格式有效率 | 改对 | 改错 | 净 | McNemar p | 耗时比 | 调用 |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")

    exps = [d.name for d in sorted(RUNS.iterdir()) if (d / "summary.json").exists() and d.name != args.base]
    # 基线排最后单独一行
    lines.insert(3, f"| *{args.base}* | *{base_s['accuracy']*100:.2f}%* | — | *{base_s['format_validity']*100:.2f}%* | — | — | — | — | *1.00x* | *1* |")

    detail = []
    for e in exps:
        s, rows = load(e)
        if s is None:
            continue
        omap = {r["qid"]: r for r in rows}
        fixed = broke = 0
        for q, rb in base_map.items():
            ro = omap.get(q)
            if ro is None:
                continue
            cb = pred(rb) == rb["gold"]
            co = pred(ro) == ro["gold"]
            if not cb and co:
                fixed += 1
            elif cb and not co:
                broke += 1
        d = (s["accuracy"] - base_s["accuracy"]) * 100
        p = mcnemar_exact(fixed, broke)
        ratio = s["avg_seconds_per_item"] / base_s["avg_seconds_per_item"] if base_s["avg_seconds_per_item"] else 0
        lines.append(
            f"| {e} | {s['accuracy']*100:.2f}% | {d:+.2f} | {s['format_validity']*100:.2f}% | "
            f"{fixed} | {broke} | {fixed-broke:+d} | {p:.4f} | {ratio:.2f}x | {s['calls_per_item']} |"
        )
        detail.append((e, s, rows, fixed, broke, d, ratio))

    # 学科分解
    lines.append("\n## 各学科准确率（%）\n")
    subjects = sorted({k for e, s, *_ in detail for k in s.get("by_subject", {})} | set(base_s.get("by_subject", {})))
    short = {
        "chinese_language_and_literature": "语文",
        "college_economics": "经济",
        "college_physics": "物理",
        "computer_network": "网络",
        "high_school_chemistry": "化学",
        "high_school_geography": "地理",
        "high_school_history": "历史",
        "high_school_mathematics": "数学",
    }
    header = "| 实验 | " + " | ".join(short.get(s, s[:6]) for s in subjects) + " |"
    lines.append(header)
    lines.append("|---" * (len(subjects) + 1) + "|")
    lines.append("| 基线 | " + " | ".join(f"{base_s['by_subject'][s]['accuracy']*100:.0f}" for s in subjects) + " |")
    for e, s, rows, fixed, broke, d, ratio in detail:
        cells = []
        for sub in subjects:
            v = s.get("by_subject", {}).get(sub)
            cells.append(f"{v['accuracy']*100:.0f}" if v else "—")
        lines.append(f"| {e} | " + " | ".join(cells) + " |")

    out = ROOT / "reports" / "comparison.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
