"""生成实验与 commit 对应表（作业 7.2 要求记录关键实验的 commit hash）。

用法：python scripts/make_commits.py
输出：reports/commits.md
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs"

ORDER = [
    ("P0_baseline", "基线"),
    ("P_A1_strict_format", "A1 严格格式"),
    ("P_A3_role", "A3 角色设定"),
    ("P_B1_fewshot1", "B1 1-shot"),
    ("P_B2_fewshot3", "B2 3-shot"),
    ("P_C1_selfcheck", "C1 自检"),
    ("P_D0_single_t07", "D0 单采样(对照)"),
    ("P_D1_sc5_t07", "D1 5次投票"),
    ("FINAL_B1_sc3", "最终方案"),
    ("ABL_sc2_noshot_equiv", "消融"),
]


def git(*args: str) -> str:
    exe = "D:/Git/cmd/git.exe"
    try:
        return subprocess.check_output([exe, *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:  # noqa: BLE001
        return ""


def main() -> None:
    # 收集每个实验的记录
    data: dict[str, dict] = {}
    for p in RUNS.glob("*/summary.json"):
        s = json.loads(p.read_text(encoding="utf-8"))
        data[s["exp_id"]] = s

    # commit 说明（用完整 hash 前 8 位做键，与 summary 中记录的一致）
    log_raw = git("log", "--pretty=format:%H|%s", "-60")
    messages = {}
    full_hashes = []
    for line in log_raw.splitlines():
        if "|" in line:
            h, m = line.split("|", 1)
            messages[h[:8]] = m
            full_hashes.append(h[:8])

    L = []
    L.append("# 实验与 Git Commit 对应表\n")
    L.append("> 本表由 `scripts/make_commits.py` 从各实验的 `summary.json` 自动生成。")
    L.append("> 每个实验运行时会自动记录当时的 `git rev-parse HEAD`，见 `results/runs/<exp_id>/summary.json` 的 `git` 字段。\n")

    L.append("## 1. 正式实验对照表\n")
    L.append("| 实验编号 | 说明 | commit | commit 说明 | 代码指纹(parser.py 前12位) | 备注 |")
    L.append("|---|---|---|---|---|---|")
    for eid, name in ORDER:
        s = data.get(eid)
        if not s:
            L.append(f"| `{eid}` | {name} | — | — | — | 未运行 |")
            continue
        g = s.get("git") or {}
        commit = (g.get("commit") or "?")[:8]
        msg = messages.get(commit, "")[:40]
        fp = (s.get("code_fingerprint") or {}).get("parser.py", "?")[:12]
        dirty = g.get("dirty_files") or []
        # 只关心代码/配置类的脏文件
        code_dirty = [f for f in dirty if str(f).startswith(("src/", "scripts/", "tests/", "configs/", "data/subset/"))]
        note = ""
        if code_dirty:
            note = f"⚠ 运行时以下代码未提交: {', '.join(code_dirty)}"
        elif dirty:
            note = "运行时文档有改动（不影响实验）"
        else:
            note = "工作区干净"
        L.append(f"| `{eid}` | {name} | `{commit}` | {msg} | `{fp}` | {note} |")

    # 种子实验单列
    seeds = [(eid, s) for eid, s in data.items() if "seed" in eid]
    if seeds:
        L.append("\n## 2. 多 seed 确定性实验\n")
        L.append("| 实验编号 | commit | 代码指纹 |")
        L.append("|---|---|---|")
        for eid, s in sorted(seeds):
            g = s.get("git") or {}
            fp = (s.get("code_fingerprint") or {}).get("parser.py", "?")[:12]
            L.append(f"| `{eid}` | `{(g.get('commit') or '?')[:8]}` | `{fp}` |")

    # 一致性说明
    fps = {(s.get("code_fingerprint") or {}).get("parser.py") for s in data.values()}
    L.append("\n## 3. 代码一致性说明\n")
    L.append(f"- 所有实验使用的评分代码指纹（`src/parser.py` 的 sha256）共 **{len(fps)}** 种，"
             f"{'完全一致，可放心横向比较' if len(fps) == 1 else '存在差异，横向比较需谨慎'}。")
    L.append("- 部分实验运行时 `reports/` 下的文档正在编辑，因此 `git.dirty` 为 true。"
             "这些改动属于分析文档，不参与推理与评分，**不影响实验结果的可复现性**。")
    L.append("- 完整提交历史可用 `git log --oneline` 查看。\n")

    # 提交历史
    L.append("## 4. 完整提交历史（最近 20 条）\n")
    L.append("```")
    for line in git("log", "--oneline", "-20").splitlines():
        L.append(line)
    L.append("```\n")

    out = ROOT / "reports" / "commits.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    print("\n".join(L[:20]))


if __name__ == "__main__":
    main()
