"""实验执行入口：基线 / 改进 / 消融 全部走这一个脚本，保证协议一致。

设计（对应作业 3.2 / 7.2）：
- 一份配置 = 一次正式实验（experiment id, 负责人, 改动说明, 随机种子, 解码参数...）
- 逐题记录写入 `results/runs/<exp_id>/items.jsonl`（完整输入、原始输出、抽取选项、评分、耗时、异常）
- 汇总写入 `results/runs/<exp_id>/summary.json` 与 `run_meta.json`（含 commit/代码指纹）
- 评分规则在 `src/parser.py` 中冻结，任何配置都调用同一函数

用法示例：
    python scripts/run_eval.py --config configs/exp_p0_baseline.json
    python scripts/run_eval.py --config configs/exp_p0_baseline.json --limit 5 --dry-run
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from parser import parse_answer, score_item, vote  # noqa: E402
from health import BatchHealthChecker, post_check  # noqa: E402
from prompts import Question, build_prompt, build_selfcheck_prompt  # noqa: E402
from runner import GenConfig, ModelRunner  # noqa: E402

CST = timezone.utc  # 统一使用 UTC 时间戳，报告中换算为本地时间


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_info() -> dict:
    """记录当前仓库的 commit hash 与工作区是否干净（作业 7.2 要求）。

    Git 可执行文件按以下顺序查找：
      1. 桌面版 Git（若已安装）
      2. 便携版 MinGit（位于项目外的 _tools/GitMinGit，不随项目提交）
      3. 系统 PATH 中的 git
    """
    import shutil
    import subprocess

    candidates = [
        Path(r"D:\Git\cmd\git.exe"),
        Path(r"C:\Program Files\Git\cmd\git.exe"),
        ROOT.parent / "_tools" / "GitDesktop" / "cmd" / "git.exe",
        ROOT.parent / "_tools" / "GitMinGit" / "cmd" / "git.exe",
    ]
    exe = None
    for c in candidates:
        if c.exists():
            exe = str(c)
            break
    if exe is None:
        exe = shutil.which("git") or "git"

    info: dict = {"commit": None, "dirty": None, "git_exe": exe}
    try:
        info["commit"] = subprocess.check_output(
            [exe, "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
        st = subprocess.check_output(
            [exe, "status", "--porcelain"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        )
        info["dirty_files"] = [ln[3:].strip() for ln in st.splitlines() if ln.strip()]
        info["dirty"] = bool(info["dirty_files"])
    except Exception:  # noqa: BLE001
        pass
    return info


def load_subset(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def load_demos(subset_subjects: list[str], k: int, mode: str) -> dict[str, list[Question]]:
    """少样本示例：**只能**取自 dev 集（不属于评测子集）。"""
    if k <= 0:
        return {}
    out: dict[str, list[Question]] = {}
    raw = ROOT / "data" / "raw" / "ceval"
    for subj in subset_subjects:
        import pyarrow.parquet as pq

        tbl = pq.read_table(raw / subj / "dev-00000-of-00001.parquet").to_pylist()
        demos = []
        for r in tbl[:k]:
            demos.append(
                Question(
                    subject=subj,
                    split="dev",
                    qid=f"{subj}:dev:{r['id']}",
                    question=r["question"],
                    options={k2: r[k2] for k2 in "ABCD"},
                    answer=r["answer"],
                    explanation=r.get("explanation", ""),
                )
            )
        out[subj] = demos
    return out


def subject_zh_map() -> dict[str, str]:
    p = ROOT / "data" / "raw" / "ceval" / "subjects.json"
    if p.exists():
        d = json.loads(p.read_text(encoding="utf-8"))
        return {k: v["zh"] for k, v in d.items()}
    return {}


def verify_frozen_subset(subset_path: Path) -> None:
    """**防返工保护**：启动前校验评测子集未被改动。

    依据 `configs/subset_v1.json` 中记录的 sha256（由 build_subset.py 按实际写盘字节计算）。
    - 全量子集（subset_v1.jsonl）必须与记录的 sha256 完全一致；
    - 派生子集（如 subset_v1_head60.jsonl 波动实验用）必须是全量子集的**前缀**。

    任何不一致都直接终止，避免把不同子集的结果混在一起。
    """
    frozen = ROOT / "configs" / "subset_v1.json"
    if not frozen.exists():
        raise SystemExit(f"[abort] 找不到冻结协议 {frozen}")
    meta = json.loads(frozen.read_text(encoding="utf-8-sig"))
    expect = meta["subset_sha256"]
    full = ROOT / "data" / "subset" / "subset_v1.jsonl"
    actual = sha256_file(full)
    if actual != expect:
        raise SystemExit(
            "[abort] 子集被改动，拒绝运行！\n"
            f"  记录值: {expect}\n  实际值: {actual}\n"
            "  如确需变更子集，请重新生成并更新 configs/subset_v1.json，再重跑全部实验。"
        )
    if subset_path.resolve() == full.resolve():
        print(f"[guard] 子集校验通过（全量 {meta.get('n_items')} 题, sha256={expect[:16]}…）")
        return

    # 派生子集：必须是全量的前缀（按 qid 顺序逐条一致）
    head = [json.loads(x) for x in subset_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    allr = [json.loads(x) for x in full.read_text(encoding="utf-8").splitlines() if x.strip()]
    if len(head) > len(allr) or [r["qid"] for r in head] != [r["qid"] for r in allr[: len(head)]]:
        raise SystemExit(
            f"[abort] 派生子集 {subset_path.name} 与全量子集不一致（不是前 {len(head)} 题）。\n"
            "  请用 build_subset 重新生成。"
        )
    print(
        f"[guard] 子集校验通过（派生 {subset_path.name}: 全量前 {len(head)} 题，"
        f"全量 sha256={expect[:16]}…）"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 题（调试用，结果标 dry_run）")
    ap.add_argument("--outdir", default="results/runs")
    ap.add_argument("--force", action="store_true", help="跳过子集校验（不建议使用）")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8-sig"))

    # 配置自检（防止"改动实际没生效"白跑几小时）
    sys.path.insert(0, str(ROOT / "scripts"))
    from check_configs import validate_config  # noqa: E402

    cfg_problems = validate_config(cfg)
    if cfg_problems and not args.force:
        for pb in cfg_problems:
            print(f"[abort] 配置错误: {pb}", file=sys.stderr)
        raise SystemExit("[abort] 配置自检未通过，已终止。修复后重试（或 --force 强制跳过）。")

    exp_id = cfg["exp_id"]
    outdir = ROOT / args.outdir / exp_id

    subset_path = ROOT / cfg.get("subset", "data/subset/subset_v1.jsonl")
    if not subset_path.exists():
        raise SystemExit(f"[abort] 子集文件不存在: {subset_path}")
    if not args.force:
        verify_frozen_subset(subset_path)
    else:
        print("[guard] 警告：已用 --force 跳过子集校验", file=sys.stderr)

    # 清理同名旧结果，避免半截数据或旧子集数据混入
    if outdir.exists():
        import shutil

        shutil.rmtree(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    items = load_subset(subset_path)
    if args.limit:
        items = items[: args.limit]

    zh = subject_zh_map()
    subjects = sorted({it["subject"] for it in items})
    demos = load_demos(subjects, int(cfg.get("n_shots", 0)), cfg.get("demo_mode", "answer_only"))

    gc = GenConfig(**cfg.get("gen", {}))
    runner = ModelRunner(cfg["model_path"], gc)

    mode = cfg.get("mode", "single")  # single | selfcheck | selfconsistency
    n_samples = int(cfg.get("n_samples", 1))
    sc_variant = cfg.get("selfcheck_variant", "c1_reexamine")

    print(json.dumps({"exp_id": exp_id, "n_items": len(items), "mode": mode, "gen": gc.to_dict()}, ensure_ascii=False))

    t_start = time.perf_counter()
    records: list[dict] = []
    checker = BatchHealthChecker(exp_id, len(items))
    # ---- 分批迭代（批次内左填充生成，单题耗时按批均摊后再按 token 折算）----
    bs = max(1, gc.batch_size)
    n_batches = (len(items) + bs - 1) // bs
    for start in range(0, len(items), bs):
        chunk = items[start : start + bs]
        prompts = []
        for it in chunk:
            q = Question(
                subject=it["subject"], split=it["split"], qid=it["qid"],
                question=it["question"], options={k: it[k] for k in "ABCD"},
                answer=it["answer"], explanation=it.get("explanation", ""),
            )
            prompts.append(
                build_prompt(
                    q,
                    variant=cfg.get("prompt", "p0_baseline"),
                    subject_zh=zh.get(it["subject"], it["subject"]),
                    demos=demos.get(it["subject"]) if cfg.get("n_shots", 0) else None,
                    demo_mode=cfg.get("demo_mode", "answer_only"),
                )
            )

        if mode == "single":
            texts, stats = runner.generate_batch(prompts)
            per_item = stats["gen_seconds"] / len(chunk)
            for it, p, t, trunc in zip(chunk, prompts, texts, stats["truncated"]):
                pr = parse_answer(t)
                records.append(
                    {
                        "qid": it["qid"], "subject": it["subject"], "category": it["category"],
                        "split": it["split"], "prompt_sha256": hashlib.sha256(p.encode()).hexdigest(),
                        "prompt": p if cfg.get("save_prompt", False) else None,
                        "raw_output": t, "pred": pr.pred, "parse_rule": pr.rule,
                        "parse_conflicting": pr.conflicting,
                        "format_valid": pr.valid, "gold": it["answer"],
                        "correct": pr.pred == it["answer"],
                        "truncated": bool(trunc),
                        "gen_seconds": per_item, "batch_gen_seconds": stats["gen_seconds"],
                        "new_tokens": stats["new_tokens"] // len(chunk),
                        "status": "ok",
                        "timestamp": datetime.now(CST).isoformat(timespec="seconds"),
                    }
                )
            # 批次健康检查（异常立即中止，避免跑完几小时才发现）
            checker.check_batch([parse_answer(t).pred for t in texts], texts, start // bs)
            for r in records[-len(chunk):]:
                checker.check_record(r["parse_rule"])
        elif mode == "selfconsistency":
            # 方向 D：同一提示重复采样 n_samples 次，取多数投票（解析规则与单次一致）
            exp_texts, exp_stats = runner.generate_batch(prompts * n_samples)
            per_item = exp_stats["gen_seconds"] / len(chunk)
            for j, (it, p) in enumerate(zip(chunk, prompts)):
                outs = [exp_texts[j + s * len(chunk)] for s in range(n_samples)]
                truncs = [exp_stats["truncated"][j + s * len(chunk)] for s in range(n_samples)]
                prs = [parse_answer(t) for t in outs]
                votes = [pr.pred for pr in prs]
                final = vote(votes)
                records.append(
                    {
                        "qid": it["qid"], "subject": it["subject"], "category": it["category"],
                        "split": it["split"], "prompt_sha256": hashlib.sha256(p.encode()).hexdigest(),
                        "prompt": p if cfg.get("save_prompt", False) else None,
                        "raw_outputs": outs, "preds_per_sample": votes,
                        "final_pred": final, "n_valid_votes": sum(v is not None for v in votes),
                        "format_valid": final is not None, "gold": it["answer"],
                        "correct": final == it["answer"],
                        "truncated": any(truncs),
                        "gen_seconds": per_item * n_samples,
                        "new_tokens": exp_stats["new_tokens"] // (len(chunk) * n_samples),
                        "status": "ok",
                        "timestamp": datetime.now(CST).isoformat(timespec="seconds"),
                    }
                )
            # 健康检查：每条采样的解析结果都要能正常产出（全批次无效即中止）
            flat_preds = [parse_answer(t).pred for t in exp_texts]
            checker.check_batch(flat_preds, exp_texts, start // bs)
            for r in records[-len(chunk):]:
                for v in r["preds_per_sample"]:
                    checker.check_record("valid" if v else "none")

        elif mode == "selfcheck":
            # 方向 C：两阶段 —— 先按 prompt 变体生成，再做自检
            texts1, st1 = runner.generate_batch(prompts)
            prompts2 = []
            for it, t1 in zip(chunk, texts1):
                q = Question(
                    subject=it["subject"], split=it["split"], qid=it["qid"],
                    question=it["question"], options={k: it[k] for k in "ABCD"},
                )
                prompts2.append(
                    build_selfcheck_prompt(q, zh.get(it["subject"], it["subject"]), t1, variant=sc_variant)
                )
            texts2, st2 = runner.generate_batch(prompts2)
            per_item = (st1["gen_seconds"] + st2["gen_seconds"]) / len(chunk)
            for it, p1, t1, t2, tr1, tr2 in zip(chunk, prompts, texts1, texts2, st1["truncated"], st2["truncated"]):
                pr1 = parse_answer(t1)
                pr2 = parse_answer(t2)
                records.append(
                    {
                        "qid": it["qid"], "subject": it["subject"], "category": it["category"],
                        "split": it["split"], "prompt_sha256": hashlib.sha256(p1.encode()).hexdigest(),
                        "prompt": p1 if cfg.get("save_prompt", False) else None,
                        "raw_output": t1, "first_pred": pr1.pred, "first_rule": pr1.rule,
                        "selfcheck_output": t2, "pred": pr2.pred, "parse_rule": pr2.rule,
                        "changed": pr1.pred != pr2.pred,
                        "format_valid": pr2.valid, "gold": it["answer"],
                        "correct": pr2.pred == it["answer"],
                        "correct_first": pr1.pred == it["answer"],
                        "truncated": bool(tr1 or tr2),
                        "gen_seconds": per_item,
                        "new_tokens": (st1["new_tokens"] + st2["new_tokens"]) // len(chunk),
                        "status": "ok",
                        "timestamp": datetime.now(CST).isoformat(timespec="seconds"),
                    }
                )
            # 健康检查：只看第一轮（第二轮格式失败是 C1 的已知现象，不作为崩溃信号）
            checker.check_batch([parse_answer(t).pred for t in texts1], texts1, start // bs)
            for r in records[-len(chunk):]:
                checker.check_record(r["parse_rule"])
        else:
            raise ValueError(mode)

        # 进度与健康摘要（每 20 批打印一次，便于长时间运行时观察）
        if (start // bs + 1) % 20 == 0 or (start // bs + 1) == n_batches:
            done = start // bs + 1
            print(
                f"[progress] {exp_id} 批次 {done}/{n_batches} "
                f"({len(records)}/{len(items)} 题) "
                f"无效 {checker.invalid}/{checker.records} "
                f"({checker.invalid/max(1,checker.records)*100:.1f}%)",
                flush=True,
            )

    wall = time.perf_counter() - t_start
    runner.unload()

    # ---------- 汇总 ----------
    def pred_of(r: dict) -> str | None:
        if mode == "selfconsistency":
            return r["final_pred"]
        return r["pred"]

    n = len(records)
    n_correct = sum(1 for r in records if pred_of(r) == r["gold"])
    n_valid = sum(1 for r in records if pred_of(r) is not None)
    by_subject = defaultdict(lambda: {"n": 0, "correct": 0, "valid": 0, "seconds": 0.0, "tokens": 0})
    for r in records:
        s = by_subject[r["subject"]]
        s["n"] += 1
        s["correct"] += int(pred_of(r) == r["gold"])
        s["valid"] += int(pred_of(r) is not None)
        s["seconds"] += r["gen_seconds"]
        s["tokens"] += r["new_tokens"]

    summary = {
        "exp_id": exp_id,
        "config": cfg,
        "model_info": runner.info,
        "subset_sha256": sha256_file(subset_path),
        "n_items": n,
        "accuracy": n_correct / n if n else 0.0,
        "format_validity": n_valid / n if n else 0.0,
        "n_correct": n_correct,
        "n_format_invalid": n - n_valid,
        "n_truncated": sum(1 for r in records if r.get("truncated")),
        "truncation_rate": sum(1 for r in records if r.get("truncated")) / n if n else 0.0,
        "total_gen_seconds": sum(r["gen_seconds"] for r in records),
        "avg_seconds_per_item": (sum(r["gen_seconds"] for r in records) / n) if n else 0.0,
        "wall_seconds": wall,
        "avg_new_tokens": (sum(r["new_tokens"] for r in records) / n) if n else 0.0,
        "calls_per_item": 1 if mode == "single" else (n_samples if mode == "selfconsistency" else 2),
        "by_subject": {
            k: {
                "n": v["n"],
                "accuracy": v["correct"] / v["n"],
                "format_validity": v["valid"] / v["n"],
                "avg_seconds": v["seconds"] / v["n"],
                "avg_tokens": v["tokens"] / v["n"],
            }
            for k, v in sorted(by_subject.items())
        },
        "status_counts": {},
        "code_fingerprint": {
            "parser.py": sha256_file(ROOT / "src" / "parser.py"),
            "prompts.py": sha256_file(ROOT / "src" / "prompts.py"),
            "runner.py": sha256_file(ROOT / "src" / "runner.py"),
        },
        "git": git_info(),
        "health": checker.summary(),
        "dry_run": bool(args.limit),
        "finished_at": datetime.now(CST).isoformat(timespec="seconds"),
    }
    for r in records:
        summary["status_counts"][r["status"]] = summary["status_counts"].get(r["status"], 0) + 1

    with (outdir / "items.jsonl").open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (outdir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------- 跑后校验（不通过则非零退出，但保留现场）----------
    problems = post_check(
        exp_id,
        outdir / "items.jsonl",
        outdir / "summary.json",
        expected_n=len(items),
        subset_sha=summary["subset_sha256"],
    )
    if problems:
        print("[post-check] 发现问题：", file=sys.stderr)
        for pb in problems:
            print("  - " + pb, file=sys.stderr)
        sys.exit(2)
    print(f"[post-check] 通过（{n} 题，{len(checker.rule_counter)} 类解析规则）", flush=True)

    print(json.dumps({k: summary[k] for k in ("exp_id", "n_items", "accuracy", "format_validity",
                                              "total_gen_seconds", "avg_seconds_per_item", "avg_new_tokens")},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
