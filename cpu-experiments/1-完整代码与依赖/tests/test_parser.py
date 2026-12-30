"""parser 冻结规则的单元测试。

运行：python -m pytest tests/ -q   或   python tests/test_parser.py
（无 pytest 时直接 python 运行亦可）
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from parser import parse_answer, score_item, vote  # noqa: E402

CASES = [
    # (生成文本, 期望pred, 期望rule)
    ("A", "A", "R2"),                       # 极短回答
    ("**A**", "A", "R2"),
    ("（B）", "B", "R2"),
    ("答案：C", "C", "R1"),                  # 官方模板
    ("答案: D", "D", "R1"),
    ("答案是 B", "B", "R1"),
    ("答案解析：本题……A选项错误。\n答案：B", "B", "R1"),     # 推理中字母不当答案
    ("A 选项显然错误，B 也不对，\n答案：C", "C", "R1"),       # 多字母，取标记行
    ("答案：A\n等等，重新检查后\n答案：D", "D", "R1"),        # 多次答案取最后一个
    ("让我们一步一步思考，\n1. …\n2. …\n所以答案是B。", "B", "R3"),
    ("因此，正确选项是 C。", "C", "R3"),
    ("我选D。", "D", "R3"),
    ("这道题我不会。", None, "none"),         # 无法确定 => 无效
    ("", None, "none"),
    (None, None, "none"),
    ("A. 1\nB. 2\nC. 3", None, "none"),     # 只复述选项，不给答案 => 无效
    ("根据题意分析，选项A是正确的，因为……", None, "none"),  # 推理中间字母不算（无标记行）
    ("分析：A 与 C 均不对，最终我倾向于……", None, "none"),
    ("答案：E", None, "none"),               # E 不在 ABCD
    ("Answer: A", None, "none"),             # 仅支持中文标记格式（英文格式记为无效，规则固定）
    # 回归：Python 3.14.7 的 re 对非 ASCII 负向后行断言异常（(?<!是)答案 会命中 "所以答案是B"），
    # 因此 R1 改用「行首/句末 + 答案」显式模式；下面确保规则仍然正确。
    ("所以答案是B，因为……", "B", "R3"),
    # R0：首行单独字母 + 换行解释（Qwen2.5 在 "答案：" 之后最常见的续写）
    ("B\n\n解析：\nA选项，“于”引出行为的对象", "B", "R0"),
    ("D\n\n答案是D。词的基本义是指……", "D", "R0"),
    ("（C）\n解析略", "C", "R0"),
    ("A\n", "A", "R2"),                      # 只有首行 + 空行 → 走 R2（整段就是一个字母）
    ("A 选项不对\nB 也不对", None, "none"),   # 首行不是单独字母 → 不算
]


def run() -> int:
    fails = 0
    for text, exp_pred, exp_rule in CASES:
        r = parse_answer(text)
        ok = (r.pred == exp_pred) and (r.rule == exp_rule)
        if not ok:
            fails += 1
            print(f"FAIL  text={text!r}\n      got=({r.pred},{r.rule}) want=({exp_pred},{exp_rule})")
    # 评分
    assert score_item("A", "A")["correct"] is True
    assert score_item(None, "A")["correct"] is False
    assert score_item(None, "A")["format_valid"] is False
    assert score_item("B", "A")["correct"] is False
    # 投票
    assert vote(["A", "A", "B"]) == "A"
    assert vote(["A", "B"]) == "A"          # 平票取字母序最小
    assert vote([None, None]) is None
    assert vote(["C", None, "C"]) == "C"
    assert vote(["A", "B", "C"]) == "A"
    print(f"{len(CASES)} parser cases, fails={fails}")
    return fails


if __name__ == "__main__":
    sys.exit(1 if run() else 0)
