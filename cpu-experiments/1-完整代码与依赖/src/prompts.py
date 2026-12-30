"""提示词模板集合。

设计要求（对应作业 3.1 / 3.2 / 十.4）：
- 评测题的参考答案/解析**绝不会**进入提示词；
- 少样本示例只能取自 dev 集（不属于本组自选子集），且以 JSONL 形式落盘留证；
- 所有模板以「函数」形式定义，输入统一的 Question 结构，便于受控对照。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

LETTERS = ("A", "B", "C", "D")

# ----------------------------------------------------------------------------
# 数据结构
# ----------------------------------------------------------------------------


@dataclass
class Question:
    subject: str
    split: str
    qid: str
    question: str
    options: dict[str, str]
    answer: str | None = None
    explanation: str | None = None
    meta: dict = field(default_factory=dict)

    @property
    def option_block(self) -> str:
        return "\n".join(f"{k}. {self.options[k]}" for k in LETTERS)


# ----------------------------------------------------------------------------
# 提示词变体
# ----------------------------------------------------------------------------
# PromptVariant 名称即实验结果里的 `prompt` 字段，必须稳定、可追溯。
PromptVariant = Literal[
    "p0_baseline",        # 官方 zero-shot answer-only 模板（基线）
    "pA1_strict_format",  # 改进 A-1：强约束输出格式
    "pA2_cot",            # 改进 A-2：链式思考（先推理后作答）
    "pA3_role_expert",    # 改进 A-3：角色/专家设定
]

# 各变体要求模型输出的「答案标记行」样式；parser 端据此做规则解析
ANSWER_LINE_PREFIX = {
    "p0_baseline": "答案：",
    "pA1_strict_format": "答案：",
    "pA2_cot": "答案：",
    "pA3_role_expert": "答案：",
}


def _subject_zh(subject_zh: str) -> str:
    return subject_zh


def build_prompt(
    q: Question,
    variant: str,
    subject_zh: str,
    demos: list[Question] | None = None,
    demo_mode: str = "answer_only",
) -> str:
    """构造单题提示词。

    demos 为空则表示 zero-shot。demos 元素必须来自 dev 集（由调用方保证）。
    demo_mode: "answer_only" 或 "cot"。
    """
    demos = demos or []
    head = f"以下是中国关于{_subject_zh(subject_zh)}考试的单项选择题，请选出其中的正确答案。\n\n"

    if variant == "p0_baseline":
        body = ""
        if demos:
            blocks = []
            for d in demos:
                blk = f"{d.question}\n{d.option_block}\n答案：{d.answer}"
                if demo_mode == "cot" and d.explanation:
                    blk = f"{d.question}\n{d.option_block}\n答案：让我们一步一步思考，\n{d.explanation.strip()}\n所以答案是{d.answer}。"
                blocks.append(blk)
            body = "\n\n".join(blocks) + "\n\n"
        return head + body + f"{q.question}\n{q.option_block}\n答案："

    if variant == "pA1_strict_format":
        body = ""
        if demos:
            body = "\n\n".join(f"{d.question}\n{d.option_block}\n答案：{d.answer}" for d in demos) + "\n\n"
        tail = (
            f"{q.question}\n{q.option_block}\n"
            "请严格按照如下格式作答，不要输出任何解释性文字：\n"
            "答案：X\n"
            "（其中 X 必须是 A、B、C、D 中的一个）\n答案："
        )
        return head + body + tail

    if variant == "pA2_cot":
        body = ""
        if demos:
            blocks = []
            for d in demos:
                exp = (d.explanation or "").strip() or "根据题意逐一排除错误选项。"
                blocks.append(
                    f"{d.question}\n{d.option_block}\n答案：让我们一步一步思考，\n{exp}\n所以答案是{d.answer}。"
                )
            body = "\n\n".join(blocks) + "\n\n"
        tail = (
            f"{q.question}\n{q.option_block}\n"
            "让我们一步一步思考，简要分析各选项后在最后一行给出最终答案，格式为：\n"
            "答案：X\n"
            "答案：让我们一步一步思考，"
        )
        return head + body + tail

    if variant == "pA3_role_expert":
        role = f"你是一位资深的中文{_subject_zh(subject_zh)}学科专家，擅长准确解答单项选择题。\n"
        body = ""
        if demos:
            body = "\n\n".join(f"{d.question}\n{d.option_block}\n答案：{d.answer}" for d in demos) + "\n\n"
        tail = f"{q.question}\n{q.option_block}\n请在最后一行给出你的选择，格式为“答案：X”。\n答案："
        return role + head + body + tail

    raise ValueError(f"unknown prompt variant: {variant}")


# ----------------------------------------------------------------------------
# 自检（方向 C）模板：第二阶段提示，输入为原题 + 模型第一轮回答
# ----------------------------------------------------------------------------
SELFCHECK_VARIANTS = ("c1_reexamine", "c2_cot_recheck")


def build_selfcheck_prompt(
    q: Question,
    subject_zh: str,
    first_answer: str,
    variant: str = "c1_reexamine",
) -> str:
    if variant == "c1_reexamine":
        return (
            f"以下是中国关于{_subject_zh(subject_zh)}考试的单项选择题。\n\n"
            f"{q.question}\n{q.option_block}\n\n"
            f"之前的回答如下：\n{first_answer}\n\n"
            "请仔细检查上述回答是否有误。如果发现错误请给出正确选项；如果没有错误请坚持原选项。\n"
            "最后一行必须严格写成“答案：X”，X 为 A、B、C、D 之一。\n答案："
        )
    if variant == "c2_cot_recheck":
        return (
            f"以下是中国关于{_subject_zh(subject_zh)}考试的单项选择题。\n\n"
            f"{q.question}\n{q.option_block}\n\n"
            f"之前的回答如下：\n{first_answer}\n\n"
            "请逐项核对 A、B、C、D 四个选项与题干的匹配关系，重新独立推导一次，然后给出最终答案。\n"
            "答完请另起一行写“答案：X”，X 为 A、B、C、D 之一。\n答案：让我们一步一步思考，"
        )
    raise ValueError(f"unknown selfcheck variant: {variant}")
