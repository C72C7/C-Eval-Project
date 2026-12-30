"""配置自检：防止"配置写错导致实验白跑"。

背景（真实教训）：
曾经 `exp_pA1_strict_format.json` 与 `exp_pA3_role.json` 的 `prompt` 字段
被写成 `p0_baseline`，导致这两个"提示词改进"实验**实际跑的就是基线**，
结果与基线逐题完全相同，被误读成"提示词改写无效"的结论。
本模块在启动时强制校验，杜绝同类问题。

用法：
    python scripts/check_configs.py           # 校验全部配置
    （run_eval.py 启动时也会自动调用 validate_config）
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# 合法提示词变体（与 src/prompts.py 保持同步）
VALID_PROMPTS = {"p0_baseline", "pA1_strict_format", "pA2_cot", "pA3_role_expert"}
BASELINE_PROMPT = "p0_baseline"

# 实验编号前缀 -> 该实验**必须**满足的约束
# 说明：A 类（提示词改进）必须使用非基线模板；B 类（少样本）必须 n_shots>0；
#       C 类必须两阶段；D 类必须采样且 n_samples>1（D0 为同预算对照，允许 n_samples=1）
RULES = {
    "P_A1": {"prompt_not_baseline"},
    "P_A3": {"prompt_not_baseline"},
    "P_B1": {"n_shots_gt_0"},
    "P_B2": {"n_shots_gt_0"},
    "P_C1": {"mode_selfcheck"},
    "P_D1": {"sampling", "n_samples_gt_1"},
    "FINAL": {"n_shots_gt_0", "sampling"},
    "ABL": {"sampling"},
}

REQUIRED_KEYS = ("exp_id", "owner", "change", "model_path", "subset", "gen", "prompt")


def validate_config(cfg: dict, strict: bool = True) -> list[str]:
    """返回问题列表（空=通过）。"""
    problems: list[str] = []

    # 1) 必填字段
    for k in REQUIRED_KEYS:
        if k not in cfg:
            problems.append(f"缺少必填字段 `{k}`")

    # 2) 提示词变体合法性（这是之前真正出过错的地方）
    prompt = cfg.get("prompt")
    if prompt not in VALID_PROMPTS:
        problems.append(
            f"prompt=`{prompt}` 不是合法变体，可选：{sorted(VALID_PROMPTS)}"
        )

    gen = cfg.get("gen") or {}

    # 3) 按实验编号施加约束
    exp_id = cfg.get("exp_id", "")
    for prefix, needs in RULES.items():
        if not exp_id.startswith(prefix):
            continue
        if "prompt_not_baseline" in needs and prompt == BASELINE_PROMPT:
            problems.append(
                f"{exp_id} 是提示词改进实验，但 prompt 仍是基线模板 `{BASELINE_PROMPT}`，"
                "改动不会生效！"
            )
        if "n_shots_gt_0" in needs and int(cfg.get("n_shots", 0)) <= 0:
            problems.append(f"{exp_id} 是少样本实验，但 n_shots={cfg.get('n_shots')}，改动不会生效！")
        if "mode_selfcheck" in needs and cfg.get("mode") != "selfcheck":
            problems.append(f"{exp_id} 是自检实验，但 mode={cfg.get('mode')}，应为 selfcheck")
        if "sampling" in needs and not gen.get("do_sample"):
            problems.append(f"{exp_id} 需要采样，但 do_sample={gen.get('do_sample')}，改动不会生效！")
        if "n_samples_gt_1" in needs and int(cfg.get("n_samples", 1)) <= 1:
            problems.append(f"{exp_id} 是投票实验，但 n_samples={cfg.get('n_samples')}，投票无意义")

    # 4) 解码参数基本合理性
    if gen.get("do_sample") and float(gen.get("temperature", 0) or 0) <= 0:
        problems.append("do_sample=True 但 temperature<=0，采样无效")
    if not gen.get("do_sample") and float(gen.get("temperature", 0) or 0) > 0:
        problems.append("do_sample=False 时 temperature 无效（greedy），请置 0 或删除该字段")
    if int(gen.get("max_new_tokens", 0) or 0) <= 0:
        problems.append("max_new_tokens 必须 > 0")

    return problems


def main() -> None:
    files = sorted((ROOT / "configs").glob("exp_*.json"))
    if not files:
        print("未找到配置")
        return
    bad = 0
    for p in files:
        cfg = json.loads(p.read_text(encoding="utf-8-sig"))
        problems = validate_config(cfg)
        status = "OK " if not problems else "FAIL"
        print(f"[{status}] {p.name:34s} exp_id={cfg.get('exp_id')}")
        for pb in problems:
            print(f"        - {pb}")
            bad += 1
    print()
    if bad:
        print(f"发现 {bad} 个问题，请修复后再运行实验。")
        sys.exit(1)
    print(f"全部 {len(files)} 个配置校验通过。")


if __name__ == "__main__":
    main()
