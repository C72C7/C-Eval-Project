"""错误分析：从 runs 中挑出 5 个以上不同类型的代表性错误案例，并做「改对/改错」交叉分析。

用法：
    python scripts/analyze_errors.py --base P0_baseline --against P_A1_strict_format P_A2_cot ...
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_run(exp_id: str, runs_dir: Path) -> dict[str, dict]:
    p = runs_dir / exp_id / "items.jsonl"
    if not p.exists():
        return {}
    out = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["qid"]] = r
    return out


def pred_of(r: dict) -> str | None:
    return r.get("final_pred", r.get("pred"))


def classify(r: dict) -> str:
    """错误类型分类。"""
    out = r.get("raw_output") or ""
    if pred_of(r) is None:
        if len(out.strip()) == 0:
            return "空输出"
        if r.get("parse_rule") == "none" and out.strip():
            if any(w in out for w in ("无法", "不会", "不确定", "抱歉")):
                return "拒答/不确定"
            return "格式不合规（未给出唯一答案）"
        return "解析失败"
    if r.get("parse_conflicting"):
        return "多次给出不同答案"
    return "知识/推理错误（格式正确但选错）"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default="results/runs")
    ap.add_argument("--base", default="P0_baseline")
    ap.add_argument("--against", nargs="*", default=[])
    ap.add_argument("--n", type=int, default=8)
    args = ap.parse_args()

    runs_dir = ROOT / args.runs_dir
    base = load_run(args.base, runs_dir)
    if not base:
        print(f"base run {args.base} not found")
        return

    # ---- 改对/改错交叉表 ----
    lines = ["# 错误分析\n", f"基线：`{args.base}`\n"]
    if args.against:
        lines.append("## 各改进相对基线的 改对 / 改错\n")
        lines.append("| 改进 | 改对 | 改错 | 净变化 | 两轮都错 | 两轮都对 | 格式无效(基线→改进) |")
        lines.append("|---|---|---|---|---|---|---|")
        for exp in args.against:
            other = load_run(exp, runs_dir)
            if not other:
                continue
            fixed = broke = both_wrong = both_right = 0
            inv_b = inv_o = 0
            for qid, rb in base.items():
                ro = other.get(qid)
                if not ro:
                    continue
                cb = pred_of(rb) == rb["gold"]
                co = pred_of(ro) == ro["gold"]
                inv_b += int(pred_of(rb) is None)
                inv_o += int(pred_of(ro) is None)
                if not cb and co:
                    fixed += 1
                elif cb and not co:
                    broke += 1
                elif not cb and not co:
                    both_wrong += 1
                else:
                    both_right += 1
            lines.append(
                f"| {exp} | {fixed} | {broke} | {fixed-broke:+d} | {both_wrong} | {both_right} | {inv_b}→{inv_o} |"
            )

    # ---- 代表性错误案例（按类型去重，优先取输出较短、信息量大的）----
    lines.append("\n## 代表性错误案例（基线）\n")
    errs = [r for r in base.values() if pred_of(r) != r["gold"]]
    by_type: dict[str, list[dict]] = {}
    for r in errs:
        by_type.setdefault(classify(r), []).append(r)

    shown = 0
    for t, rs in sorted(by_type.items(), key=lambda kv: -len(kv[1])):
        rs.sort(key=lambda r: len(r.get("raw_output") or ""))
        for r in rs[: max(1, args.n // max(1, len(by_type)))]:
            shown += 1
            out = (r.get("raw_output") or "").replace("\n", "⏎")
            lines.append(f"### 案例 {shown}｜类型：{t}｜{r['subject']}")
            lines.append(f"- qid: `{r['qid']}`")
            lines.append(f"- 参考选项: **{r['gold']}**，模型选项: **{pred_of(r) or '（无效）'}**，解析规则: `{r.get('parse_rule')}`")
            lines.append(f"- 原始输出: `{out[:300]}`")
            lines.append("")

    lines.append("\n## 各类型错误计数\n")
    lines.append("| 类型 | 数量 | 占比 |")
    lines.append("|---|---|---|")
    for t, rs in sorted(by_type.items(), key=lambda kv: -len(kv[1])):
        lines.append(f"| {t} | {len(rs)} | {len(rs)/len(errs)*100:.1f}% |")

    out = ROOT / "reports" / "error_analysis.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out} ({len(errs)} errors over {len(base)} items)")


if __name__ == "__main__":
    main()
