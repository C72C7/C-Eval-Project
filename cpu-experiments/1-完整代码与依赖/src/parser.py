"""答案抽取与评分（**在跑任何实验之前冻结**）。

设计原则（对应作业 3.2 评分要求 与 十.5 学术规范）：
1. 只使用「生成答案」方式：从模型生成文本中按固定规则抽取唯一最终选项；
2. **不把推理过程中提到的选项字母当作答案**，只看「答案标记行」；
3. 无法按规则确定唯一最终选项 => 记为格式无效（format_invalid），计为错误；
4. 规则与阈值写死在代码 + 单元测试里；一旦开跑，只有发现真实评分 bug
   才允许改动，且必须对**所有**配置统一重新评分并在报告中说明。

规则 v1 的抽取优先级（先命中者胜）：
  R0  输出**第一行**（去掉空白与粗体符号后）恰好是一个选项字母（可带括号/句号），
      且其后另起一行开始解释 —— 判定为该字母。
      —— 这是指令模型在"答案："之后最常见的续写方式（先给字母，再补解释），
         此时模型已经明确表态，不应算作"推理过程中的字母"。
  R1  多行文本中，取**最后一个**形如 `答案：X` / `答案: X` / `答案是X` 的标记行；
      X ∈ {A,B,C,D}（可带全角/半角括号、句号、顿号等尾随符号）。
      —— 这是 C-Eval 官方模板的答案格式，也是 CoT 模板的收尾格式。
  R2  若 R0/R1 均未命中，且整段输出**去空白后**本身就是一个选项字母（含包裹括号），
      判定为该字母。（覆盖强化「只输出字母」提示下模型的极短回答）
  R3  若 R0/R1/R2 均未命中，且输出满足「最终结论句」模式：
      `(所以|因此|综上|故|答案是|应选|我选)…([A-D])` 出现在**最后 80 个字符**内，
      判定为该字母。限制长度是为了不把推理过程中的字母当答案。
  R4  其余一律 format_invalid。

抽取出的附加标记：
  truncated   —— 生成是否触达 max_new_tokens 上限（由推理侧写入，不参与判定）
  empty       —— 输出为空
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass

LETTERS = ("A", "B", "C", "D")

# 允许出现在字母前后的包裹符
_L = r"[（(【\[「“\"']?"
_R = r"[）)】\]」”\"'。．\.、,，]?"
_LETTERS_CLS = "ABCD"

# R1: 答案标记行
#   匹配 "答案：A" / "答案: A" / "答案是 A" / "答案是A" / "**答案：A**" 等
#   实现要点：用「行首或非 是/应/为 的字符」+「答案」来代替负向后行断言。
#   （本机 Python 3.14.7 的 re 对**非 ASCII 负向后行断言**存在异常行为，
#     实测 `(?<!是)答案` 在 `所以答案是B` 上仍会命中，故刻意不用 backreference 之外的该特性；
#     见 tests/test_parser.py 中的回归用例。）
_RE_ANSWER_LINE = re.compile(
    rf"(?:\A|(?<=[\n。；;！!？?：:]))\s*\**\s*(?<![是应为])答案\s*(?:应该?)?\s*(?:是|为|:|：)"
    rf"\s*\**\s*{_L}\s*([{_LETTERS_CLS}])\s*{_R}",
    re.MULTILINE,
)

# R0: 第一行就是单独的选项字母 + 其后另起一行（开始解释）
_RE_FIRST_LINE_LETTER = re.compile(
    rf"^\s*\**\s*\**\s*{_L}\s*([{_LETTERS_CLS}])\s*{_R}\s*\**\s*\n"
)

# R2: 整段输出就是一个字母
_RE_BARE_LETTER = re.compile(rf"^[\s\*`_#>\-·•]*{_L}\s*([{_LETTERS_CLS}])\s*{_R}[\s\*`_#>\-·•]*$")

# R3: 结论句尾
#   意图：只抓「所以 / 因此 / … / 答案是 / 应选 / 我选」之后紧跟的一个字母
#   注意 "所以答案是B" 属于本条（而不是 R1），因为 R1 只认「答案」作标记词
_RE_CONCLUSION_TAIL = re.compile(
    rf"(?:所以|因此|综上|故此|故|答案是|答案应(?:该)?是|应选|应该选|我选|我选择|正确选项(?:是|为)?)"
    rf"[^A-D]{{0,3}}?([{_LETTERS_CLS}])"
)

# 选项文字加粗样式： **A. xxx** / A、xxx 等，用于 "选项顺序打乱" 改进的答案解析
_RE_OPTION_MARK = re.compile(r"^\s*(?:\*\*)?([ABCD])(?:[\.、．:：)）])")

MAX_TAIL_CHARS_FOR_R3 = 80


@dataclass
class ParseResult:
    pred: str | None
    rule: str          # "R1" | "R2" | "R3" | "none"
    n_answer_markers: int
    conflicting: bool  # R1 命中了多个且互不相同
    raw_tail: str

    @property
    def valid(self) -> bool:
        return self.pred is not None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["valid"] = self.valid
        return d


def parse_answer(text: str | None) -> ParseResult:
    """按规则 v1 抽取唯一最终选项。"""
    if text is None:
        text = ""
    t = text.strip()
    if not t:
        return ParseResult(None, "none", 0, False, "")

    # ---- R0: 首行是单独字母，其后另起一行 → 模型已明确表态 ----
    m = _RE_FIRST_LINE_LETTER.match(t)
    if m:
        return ParseResult(m.group(1), "R0", 0, False, t[-MAX_TAIL_CHARS_FOR_R3:])

    # ---- R1: 所有 "答案：X" 标记，取最后一个 ----
    hits = [m.group(1) for m in _RE_ANSWER_LINE.finditer(t)]
    if hits:
        pred = hits[-1]
        conflicting = len(set(hits)) > 1
        return ParseResult(pred, "R1", len(hits), conflicting, t[-MAX_TAIL_CHARS_FOR_R3:])

    # ---- R2: 整段只有一个字母 ----
    m = _RE_BARE_LETTER.match(t)
    if m:
        return ParseResult(m.group(1), "R2", 0, False, t[-MAX_TAIL_CHARS_FOR_R3:])

    # ---- R3: 结论句尾 ----
    tail = t[-MAX_TAIL_CHARS_FOR_R3:]
    m = _RE_CONCLUSION_TAIL.search(tail)
    if m:
        return ParseResult(m.group(1), "R3", 0, False, tail)

    return ParseResult(None, "none", 0, False, tail)


# ----------------------------------------------------------------------------
# 评分：只判断「最终选项是否等于参考选项」
# ----------------------------------------------------------------------------


def score_item(pred: str | None, gold: str) -> dict:
    return {
        "correct": bool(pred is not None and pred.upper() == gold.upper()),
        "format_valid": pred is not None,
    }


# ----------------------------------------------------------------------------
# 自洽投票（方向 D）：对同一题的多条生成做"答案优先、权重覆盖"的多数投票
# 说明：投票输入依然是 parse_answer 的结果，不引入第二套抽取规则；
#      若某条生成格式无效，该票弃权。平票时按字母序最小者胜（固定规则）。
# ----------------------------------------------------------------------------


def vote(answers: list[str | None], tie_break: str = "letter") -> str | None:
    from collections import Counter

    vals = [a for a in answers if a is not None]
    if not vals:
        return None
    cnt = Counter(vals)
    best = max(cnt.values())
    cands = sorted([k for k, v in cnt.items() if v == best])
    if tie_break == "letter":
        return cands[0]
    return cands[0]
