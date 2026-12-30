"""汇总所有实验，生成核心结果表（Markdown + CSV）。

用法：
    python scripts/make_tables.py [--runs-dir results/runs] [--out reports]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default="results/runs")
    ap.add_argument("--out", default="reports")
    args = ap.parse_args()

    runs = sorted((ROOT / args.runs_dir).glob("*/summary.json"))
    if not runs:
        print("no runs found")
        return

    rows = []
    for p in runs:
        s = json.loads(p.read_text(encoding="utf-8"))
        rows.append(
            {
                "exp_id": s["exp_id"],
                "owner": s.get("config", {}).get("owner", ""),
                "change": s.get("config", {}).get("change", ""),
                "n": s["n_items"],
                "acc": s["accuracy"],
                "valid": s["format_validity"],
                "n_invalid": s["n_format_invalid"],
                "avg_s": s["avg_seconds_per_item"],
                "total_s": s["total_gen_seconds"],
                "avg_tok": s["avg_new_tokens"],
                "calls": s["calls_per_item"],
                "by_subject": s.get("by_subject", {}),
            }
        )

    base = next((r for r in rows if r["exp_id"] in ("P0_baseline",)),
                min(rows, key=lambda r: r["exp_id"]))
    # 输出顺序：基线 → 改进
    order = {"P0_baseline": 0}
    rows.sort(key=lambda r: (order.get(r["exp_id"], 1), r["exp_id"]))

    outdir = ROOT / args.out
    outdir.mkdir(parents=True, exist_ok=True)

    lines = []
    lines.append("# 核心结果表（自动生成，勿手改）\n")
    lines.append(f"基线：`{base['exp_id']}`（{base['n']} 题，准确率 {base['acc']*100:.2f}%）\n")
    lines.append("| 实验 | 负责人 | 改动 | 题数 | 准确率 | Δ vs 基线(pp) | 格式有效率 | 无效题数 | 单题耗时(s) | 相对基线耗时 | 平均新token | 调用次数 |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        dacc = (r["acc"] - base["acc"]) * 100
        dacc_s = "—" if r is base else f"{dacc:+.2f}"
        ratio = "—" if r is base or not base["avg_s"] else f"{r['avg_s']/base['avg_s']:.2f}x"
        lines.append(
            f"| {r['exp_id']} | {r['owner']} | {r['change']} | {r['n']} | "
            f"{r['acc']*100:.2f}% | {dacc_s} | {r['valid']*100:.2f}% | {r['n_invalid']} | "
            f"{r['avg_s']:.3f} | {ratio} | {r['avg_tok']:.0f} | {r['calls']} |"
        )

    # 学科明细
    subjects = sorted({s for r in rows for s in r["by_subject"]})
    lines.append("\n## 各学科准确率\n")
    lines.append("| 实验 | " + " | ".join(subjects) + " |")
    lines.append("|---" * (len(subjects) + 1) + "|")
    for r in rows:
        cells = []
        for s in subjects:
            v = r["by_subject"].get(s)
            cells.append("—" if not v else f"{v['accuracy']*100:.0f}%")
        lines.append(f"| {r['exp_id']} | " + " | ".join(cells) + " |")

    (outdir / "results_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # CSV
    csv_lines = ["exp_id,owner,change,n,accuracy,delta_pp,format_validity,n_invalid,avg_seconds,seconds_ratio,avg_new_tokens,calls"]
    for r in rows:
        dacc = (r["acc"] - base["acc"]) * 100
        ratio = "" if r is base or not base["avg_s"] else f"{r['avg_s']/base['avg_s']:.3f}"
        csv_lines.append(
            f'"{r["exp_id"]}","{r["owner"]}","{r["change"]}",{r["n"]},{r["acc"]:.4f},{dacc:.2f},'
            f'{r["valid"]:.4f},{r["n_invalid"]},{r["avg_s"]:.4f},{ratio},{r["avg_tok"]:.1f},{r["calls"]}'
        )
    (outdir / "results_table.csv").write_text("\n".join(csv_lines) + "\n", encoding="utf-8")
    print(f"wrote {outdir/'results_table.md'} and .csv ({len(rows)} runs)")


if __name__ == "__main__":
    main()
