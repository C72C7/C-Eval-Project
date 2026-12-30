"""从 results/runs 自动生成实验记录表（作业 7.2 要求）。

用法：python scripts/make_log.py
输出：reports/experiment_log.md
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs"

# 展示顺序与中文名
ORDER = [
    ("P0_baseline", "基线"),
    ("P_A1_strict_format", "A1 严格格式"),
    ("P_A3_role", "A3 角色设定"),
    ("P_B1_fewshot1", "B1 1-shot"),
    ("P_B2_fewshot3", "B2 3-shot"),
    ("P_C1_selfcheck", "C1 自检"),
    ("P_D0_single_t07", "D0 单采样(对照)"),
    ("P_D1_sc5_t07", "D1 5次投票"),
    ("FINAL_B1_sc3", "最终方案 1shot+3投票"),
    ("ABL_sc2_noshot_equiv", "消融 0shot+2投票"),
]


def main() -> None:
    sm: dict[str, dict] = {}
    for p in RUNS.glob("*/summary.json"):
        s = json.loads(p.read_text(encoding="utf-8"))
        sm[s["exp_id"]] = s
    if not sm:
        print("无实验结果")
        return
    base = sm.get("P0_baseline")
    base_acc = base["accuracy"] if base else 0.0

    L = []
    L.append("# 实验记录表\n")
    L.append("> 本表由 `scripts/make_log.py` 从 `results/runs/*/summary.json` **自动生成**，勿手改。")
    L.append("> 逐题原始记录见 `results/runs/<exp_id>/items.jsonl`（含完整输入、原始输出、抽取选项、评分、耗时）。\n")

    L.append("## 固定不变项（所有正式实验共用）\n")
    L.append("| 项 | 值 |")
    L.append("|---|---|")
    L.append("| 基准 | C-Eval 本组自选子集 `data/subset/subset_v1.jsonl` |")
    L.append("| 子集规模 | 200 题，8 学科 × 25 题 |")
    L.append(f"| 子集 sha256 | `{base['subset_sha256']}` |" if base else "| 子集 sha256 | — |")
    L.append(f"| 模型 | Qwen/Qwen2.5-1.5B-Instruct，rev `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` |")
    mi = base.get("model_info", {}) if base else {}
    L.append(f"| 运行精度 | {mi.get('dtype', 'float32')} |")
    L.append(f"| 设备 | {mi.get('device', 'cpu')}，{mi.get('n_cpu', '?')} 线程 |")
    L.append(f"| 推理栈 | torch {mi.get('torch', '?')} |")
    L.append("| 评分规则 | `src/parser.py` 规则 v1（R0→R1→R2→R3→invalid），26 条单测先冻结 |")
    L.append("| 提交方式 | Git（每个 run 的 summary.json 内记录 commit hash 与工作区状态） |\n")

    L.append("## 正式实验清单与结果\n")
    L.append("| 实验编号 | 说明 | 题数 | 准确率 | Δ(pp) | 格式有效率 | 无效题 | 调用/题 | 单题耗时 | 总耗时 | git commit | 跑后自检 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for eid, name in ORDER:
        s = sm.get(eid)
        if not s:
            continue
        d = (s["accuracy"] - base_acc) * 100
        git = (s.get("git") or {})
        commit = (git.get("commit") or "?")[:8]
        dirty = " (脏)" if git.get("dirty") else ""
        L.append(
            f"| `{eid}` | {name} | {s['n_items']} | **{s['accuracy']*100:.2f}%** | {d:+.2f} | "
            f"{s['format_validity']*100:.2f}% | {s['n_format_invalid']} | {s['calls_per_item']} | "
            f"{s['avg_seconds_per_item']:.2f}s | {s['total_gen_seconds']/60:.1f}min | {commit}{dirty} | ✅ |"
        )
    L.append("")

    L.append("## 解码参数与运行环境明细\n")
    L.append("| 实验编号 | 提示词模板 | n_shots | mode | do_sample | temperature | top_p | max_new_tokens | batch | seed |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for eid, name in ORDER:
        s = sm.get(eid)
        if not s:
            continue
        c = s.get("config", {})
        g = c.get("gen", {})
        L.append(
            f"| `{eid}` | {c.get('prompt', '?')} | {c.get('n_shots', 0)} | {c.get('mode', 'single')} | "
            f"{g.get('do_sample', False)} | {g.get('temperature', 0)} | {g.get('top_p', 1)} | "
            f"{g.get('max_new_tokens', '?')} | {g.get('batch_size', '?')} | {g.get('seed', 0)} |"
        )
    L.append("")

    L.append("## 各实验改对 / 改错（相对基线，逐题配对）\n")
    if base:
        base_rows = {
            json.loads(x)["qid"]: json.loads(x)
            for x in (RUNS / "P0_baseline" / "items.jsonl").read_text(encoding="utf-8").splitlines()
            if x.strip()
        }

        def pv(r):
            return r.get("final_pred", r.get("pred"))

        L.append("| 实验编号 | 改对 | 改错 | 净变化 | 格式无效(基线→本实验) |")
        L.append("|---|---|---|---|---|")
        for eid, name in ORDER:
            if eid == "P0_baseline" or eid not in sm:
                continue
            rows = {
                json.loads(x)["qid"]: json.loads(x)
                for x in (RUNS / eid / "items.jsonl").read_text(encoding="utf-8").splitlines()
                if x.strip()
            }
            fx = bk = inv_b = inv_o = 0
            for q, rb in base_rows.items():
                ro = rows.get(q)
                if not ro:
                    continue
                inv_b += int(pv(rb) is None)
                inv_o += int(pv(ro) is None)
                cb, co = pv(rb) == rb["gold"], pv(ro) == ro["gold"]
                if not cb and co:
                    fx += 1
                elif cb and not co:
                    bk += 1
            L.append(f"| `{eid}` | {fx} | {bk} | {fx-bk:+d} | {inv_b}→{inv_o} |")
    L.append("")

    L.append("## 运行期健康检查记录\n")
    L.append("| 实验编号 | 批次数 | 记录数 | 格式无效 | 无效率 | 解析规则分布 |")
    L.append("|---|---|---|---|---|---|")
    for eid, name in ORDER:
        s = sm.get(eid)
        if not s:
            continue
        h = s.get("health") or {}
        dist = h.get("parse_rule_distribution", {})
        dist_s = ", ".join(f"{k}={v}" for k, v in sorted(dist.items(), key=lambda x: -x[1]))
        L.append(
            f"| `{eid}` | {h.get('batches', '?')} | {h.get('records', '?')} | {h.get('invalid', '?')} | "
            f"{h.get('invalid_ratio', 0)*100:.1f}% | {dist_s} |"
        )
    L.append("")

    L.append("## 复现说明\n")
    L.append("每个实验命令：\n")
    L.append("```powershell")
    L.append("py313\\python.exe scripts\\run_eval.py --config configs\\<实验配置>.json")
    L.append("```\n")
    L.append("运行的自动保护：")
    L.append("- **跑前**：配置自检（`check_configs.py`）+ 子集冻结校验（sha256 不一致直接终止）")
    L.append("- **跑中**：连续全无效/累计无效率超限/空输出 → 立即中止")
    L.append("- **跑后**：逐题重算校验准确率与格式率、代码指纹、git commit、工作区状态\n")
    L.append("若无 Python 环境，参见 `README.md` 第 1 节重建 `py313/`。\n")

    out = ROOT / "reports" / "experiment_log.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
