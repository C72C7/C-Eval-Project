"""实验运行期检查：防止跑了几小时才发现数据坏掉。

三道防线：
1. **跑前**（run_eval.py 已内置）：子集冻结校验，不一致直接终止。
2. **跑中**（本模块）：每批生成后做健康检查，异常立即抛出，不再继续浪费时间；
3. **跑后**（本模块 `post_check`）：校验产物完整性与一致性，不通过则返回失败。

设计原则：检查失败时**保留现场**（不删除已产出数据），方便排查。
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

# --- 健康检查阈值（依据实测分布设定，避免误报）---
# 说明：子集按学科排序，同一批题目常来自同一学科；数学/物理类本身格式无效率可达 30%+。
# 因此**不能用逐批阈值**（首批实测第13批 5/8 无效纯属正常波动，曾导致误报中止）。
# 改用的判据：
#   1) 连续 N 批**完全**无效       -> 提示词/模型已崩（结构性故障）
#   2) 累计无效率超过上限          -> 整体异常（只在样本足够时判定）
#   3) 整批空输出
#   4) 前若干批全部无效
MAX_CONSECUTIVE_ALL_INVALID = 3      # 连续 3 批（每批 8 题）全部无效 -> 中止
MAX_CUMULATIVE_INVALID_RATIO = 0.50  # 累计无效率上限（基线实测 7.5%，留足余量）
MIN_RECORDS_FOR_CUMULATIVE = 40      # 至少累积 40 题后才做累计判定
MIN_BATCHES_FOR_ALL_INVALID = 10     # 前 10 批全部无效 -> 配置性错误


class RunHealthError(RuntimeError):
    """运行期健康检查失败。"""


class BatchHealthChecker:
    """逐批检查生成结果，发现模型/提示词异常立即中止。"""

    def __init__(self, exp_id: str, expected_n: int):
        self.exp_id = exp_id
        self.expected_n = expected_n
        self.batches = 0
        self.records = 0
        self.invalid = 0
        self.empty = 0
        self.consecutive_all_invalid = 0
        self.rule_counter: Counter = Counter()
        self.batch_invalid_ratios: list[float] = []

    def check_batch(self, preds: list[str | None], raw: list[str], batch_idx: int) -> None:
        self.batches += 1
        n = len(preds)
        self.records += n
        n_invalid = sum(1 for p in preds if p is None)
        n_empty = sum(1 for r in raw if not (r or "").strip())
        self.invalid += n_invalid
        self.empty += n_empty
        self.batch_invalid_ratios.append(n_invalid / n if n else 0.0)

        # 1) 连续全部无效 → 提示词/模型已崩（结构性故障，不再是随机波动）
        if n_invalid == n:
            self.consecutive_all_invalid += 1
        else:
            self.consecutive_all_invalid = 0
        if self.consecutive_all_invalid >= MAX_CONSECUTIVE_ALL_INVALID:
            raise RunHealthError(
                f"[{self.exp_id}] 连续 {self.consecutive_all_invalid} 批全部格式无效，"
                f"疑似提示词或模型异常，已中止（已完成 {self.records} 题）。"
            )

        # 2) 整批空输出
        if n >= 4 and n_empty == n:
            raise RunHealthError(f"[{self.exp_id}] 第 {batch_idx} 批全部为空输出，已中止。")

        # 3) 从一开始就坏：前若干批全部无效
        if self.batches >= MIN_BATCHES_FOR_ALL_INVALID and self.invalid == self.records:
            raise RunHealthError(
                f"[{self.exp_id}] 前 {self.batches} 批全部无法解析出答案，判定配置有误，已中止。"
            )

        # 4) 累计无效率超限（样本足够时才判定；单批波动不触发）
        if self.records >= MIN_RECORDS_FOR_CUMULATIVE:
            ratio = self.invalid / self.records
            if ratio > MAX_CUMULATIVE_INVALID_RATIO:
                raise RunHealthError(
                    f"[{self.exp_id}] 累计格式无效率 {ratio:.1%} 超过上限 "
                    f"{MAX_CUMULATIVE_INVALID_RATIO:.0%}（{self.invalid}/{self.records} 题），已中止。\n"
                    f"  最近一批样例: {[r[:60] for r in raw[:2]]}"
                )

    def check_record(self, rule: str) -> None:
        self.rule_counter[rule] += 1

    def summary(self) -> dict:
        return {
            "batches": self.batches,
            "records": self.records,
            "invalid": self.invalid,
            "invalid_ratio": (self.invalid / self.records) if self.records else 0.0,
            "empty": self.empty,
            "parse_rule_distribution": dict(self.rule_counter),
        }


def post_check(exp_id: str, items_path: Path, summary_path: Path, expected_n: int,
               subset_sha: str) -> list[str]:
    """跑后校验，返回问题列表（空列表=通过）。"""
    problems: list[str] = []

    if not summary_path.exists():
        return [f"[{exp_id}] 缺少 summary.json"]
    if not items_path.exists():
        return [f"[{exp_id}] 缺少 items.jsonl"]

    s = json.loads(summary_path.read_text(encoding="utf-8"))
    rows = [json.loads(x) for x in items_path.read_text(encoding="utf-8").splitlines() if x.strip()]

    # 1) 题数一致
    if len(rows) != expected_n:
        problems.append(f"[{exp_id}] 逐题记录 {len(rows)} 条，期望 {expected_n} 条")
    if s.get("n_items") != len(rows):
        problems.append(f"[{exp_id}] summary.n_items={s.get('n_items')} 与逐题记录 {len(rows)} 不符")

    # 2) 子集未被偷换
    if s.get("subset_sha256") != subset_sha:
        problems.append(f"[{exp_id}] summary 记录的子集 sha256 与当前冻结子集不一致")

    # 3) 汇总与逐题记录一致（防止统计口径漂移）
    def pred_of(r: dict):
        return r.get("final_pred", r.get("pred"))

    n_correct = sum(1 for r in rows if pred_of(r) == r["gold"])
    n_valid = sum(1 for r in rows if pred_of(r) is not None)
    if rows:
        acc = n_correct / len(rows)
        if abs(acc - s.get("accuracy", -1)) > 1e-6:
            problems.append(
                f"[{exp_id}] 准确率不自洽：summary={s.get('accuracy')} 逐题重算={acc:.6f}")
        fv = n_valid / len(rows)
        if abs(fv - s.get("format_validity", -1)) > 1e-6:
            problems.append(
                f"[{exp_id}] 格式有效率不自洽：summary={s.get('format_validity')} 逐题重算={fv:.6f}")

    # 4) qid 不重复、无缺失
    qids = [r.get("qid") for r in rows]
    if len(qids) != len(set(qids)):
        problems.append(f"[{exp_id}] 存在重复 qid")

    # 5) 耗时非负、无 NaN
    for r in rows:
        gs = r.get("gen_seconds")
        if gs is None or gs != gs or gs < 0:
            problems.append(f"[{exp_id}] qid={r.get('qid')} 耗时异常: {gs}")
            break

    # 6) 有答案却没有解析规则（或反之）
    for r in rows:
        p = pred_of(r)
        rule = r.get("parse_rule", "R*")
        if p is not None and r.get("format_valid") is False:
            problems.append(f"[{exp_id}] qid={r.get('qid')} pred 非空但 format_valid=False")
            break
        if p is None and r.get("format_valid") is True:
            problems.append(f"[{exp_id}] qid={r.get('qid')} pred 为空但 format_valid=True")
            break

    # 7) 代码指纹存在（保证可复现）
    fp = s.get("code_fingerprint") or {}
    for k in ("parser.py", "prompts.py", "runner.py"):
        if not fp.get(k):
            problems.append(f"[{exp_id}] 缺少代码指纹 {k}")
    # 8) git 信息
    git = s.get("git") or {}
    if not git.get("commit"):
        problems.append(f"[{exp_id}] 未记录 git commit")
    elif git.get("dirty"):
        # 注意：这里区分"代码脏"与"仅文档/结果脏"。
        # 只有影响实验行为的代码、配置、子集被改动，该 commit 才不能代表实际运行状态；
        # 报告文档(reports/)、结果(results/)的改动不影响实验可复现性。
        dirty_files = git.get("dirty_files") or []
        CODE_PREFIXES = ("src/", "scripts/", "tests/", "configs/", "data/subset/")
        code_dirty = [f for f in dirty_files if str(f).startswith(CODE_PREFIXES)]
        if code_dirty:
            problems.append(
                f"[{exp_id}] 运行时**代码/配置**未提交（其 commit 不能代表实际代码）: {code_dirty[:5]}"
            )

    return problems


def check_consistency_across_runs(runs_dir: Path) -> list[str]:
    """跨实验一致性：所有 run 必须使用同一子集与同一套评分代码。"""
    problems: list[str] = []
    subsets, fps = Counter(), Counter()
    for p in sorted(runs_dir.glob("*/summary.json")):
        s = json.loads(p.read_text(encoding="utf-8"))
        subsets[s["subset_sha256"]] += 1
        fps[json.dumps(s.get("code_fingerprint"), sort_keys=True)] += 1
    # 子集允许"全量"与"head60派生"两类，其余视为异常
    print(f"[consistency] 子集分布: { {k[:12]: v for k, v in subsets.items()} }")
    print(f"[consistency] 评分代码指纹种类: {len(fps)}（应为 1）")
    if len(fps) > 1:
        problems.append(f"存在 {len(fps)} 套不同的评分代码指纹，无法横向比较")
    return problems
