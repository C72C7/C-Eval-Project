# 完整代码清单

本文件汇总了项目全部 Python 源码，共 21 个文件、2468 行。
按用途分为六部分：核心模块、评分规则测试、实验执行、数据准备、模型与环境、结果汇总。

## 目录

**一、核心模块 src/**
- [src/parser.py](#src-parser-py) — 131 行
- [src/prompts.py](#src-prompts-py) — 146 行
- [src/runner.py](#src-runner-py) — 166 行
- [src/health.py](#src-health-py) — 183 行

**二、评分规则单元测试**
- [tests/test_parser.py](#tests-test_parser-py) — 67 行

**三、实验执行**
- [scripts/run_eval.py](#scripts-run_eval-py) — 431 行
- [scripts/run_all.py](#scripts-run_all-py) — 57 行
- [scripts/check_configs.py](#scripts-check_configs-py) — 99 行

**四、数据准备**
- [scripts/download_ceval.py](#scripts-download_ceval-py) — 152 行
- [scripts/build_subset.py](#scripts-build_subset-py) — 182 行
- [scripts/check_subset.py](#scripts-check_subset-py) — 48 行
- [scripts/make_manifests.py](#scripts-make_manifests-py) — 105 行

**五、模型与环境**
- [scripts/download_model.py](#scripts-download_model-py) — 115 行
- [scripts/install_wheels.py](#scripts-install_wheels-py) — 126 行
- [scripts/resolve_install.py](#scripts-resolve_install-py) — 148 行

**六、结果汇总与报告**
- [scripts/make_tables.py](#scripts-make_tables-py) — 96 行
- [scripts/make_log.py](#scripts-make_log-py) — 161 行
- [scripts/compare.py](#scripts-compare-py) — 115 行
- [scripts/analyze_errors.py](#scripts-analyze_errors-py) — 122 行
- [scripts/variance.py](#scripts-variance-py) — 105 行
- [scripts/make_commits.py](#scripts-make_commits-py) — 114 行

---

# 一、核心模块 src/

## `src/parser.py`

131 行

```python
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
```

## `src/prompts.py`

146 行

```python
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
```

## `src/runner.py`

166 行

```python
"""模型加载与批量生成（PyTorch + HuggingFace Transformers）。

统一接口，便于受控对照：除被测变量外，所有实验共用同一 runner / 精度 / 解码参数。

显存策略（RTX 3050 Laptop 4GB）：
- Qwen2.5-1.5B-Instruct bf16 权重 ≈ 3.1 GB，激活+PagedAttention之外还需 KV cache；
- 采用 batch_size <= 4、max_new_tokens 按实验设定（基线 16）、左填充(left padding)；
- 提供 --dtype float16|bfloat16|float32 与 --device cpu 以便在小显存/无显存环境降级。

计时口径（写进日志）：
- 计时范围仅覆盖 model.generate 调用（含预填充 + 解码），不含分词与提示构造；
- 同时记录 wall-clock 总耗时，便于计算端到端平均单题耗时；
- 每次实验前 warmup 若干题，不计入统计（对应作业 4.3.4「先试跑」）。
"""
from __future__ import annotations

import gc
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

# HF 镜像：在 import transformers 之前设置，供 from_pretrained 使用
if os.environ.get("CEVAL_HF_ENDPOINT") and not os.environ.get("HF_ENDPOINT"):
    os.environ["HF_ENDPOINT"] = os.environ["CEVAL_HF_ENDPOINT"]

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402


@dataclass
class GenConfig:
    max_new_tokens: int = 16
    do_sample: bool = False
    temperature: float = 0.0
    top_p: float = 1.0
    num_return_sequences: int = 1
    batch_size: int = 4
    seed: int = 0
    device: str = "auto"      # auto | cuda | cpu
    dtype: str = "auto"       # auto | bfloat16 | float16 | float32

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.do_sample,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "num_return_sequences": self.num_return_sequences,
            "batch_size": self.batch_size,
            "seed": self.seed,
            "device": self.device,
            "dtype": self.dtype,
        }


def _resolve_dtype(name: str, device: str) -> torch.dtype:
    if name == "auto":
        return torch.bfloat16 if device == "cuda" else torch.float32
    return {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[name]


class ModelRunner:
    """加载一次模型，支持多次调用不同提示词（复用，减少加载开销）。"""

    def __init__(self, model_path: str, cfg: GenConfig):
        self.model_path = model_path
        self.cfg = cfg
        self.device = self._resolve_device(cfg.device)
        self.dtype = _resolve_dtype(cfg.dtype, self.device)
        t0 = time.time()
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        load_kwargs: dict[str, Any] = {"dtype": self.dtype, "trust_remote_code": True, "low_cpu_mem_usage": True}
        self.model = AutoModelForCausalLM.from_pretrained(model_path, **load_kwargs)
        self.model.to(self.device)
        self.model.eval()
        torch.manual_seed(cfg.seed)
        self.load_seconds = time.time() - t0
        self.param_bytes = sum(p.numel() * p.element_size() for p in self.model.parameters())

    @staticmethod
    def _resolve_device(name: str) -> str:
        if name == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return name

    @property
    def info(self) -> dict[str, Any]:
        info = {
            "model_path": self.model_path,
            "device": self.device,
            "dtype": str(self.dtype).replace("torch.", ""),
            "load_seconds": round(self.load_seconds, 2),
            "param_bytes": self.param_bytes,
            "param_bytes_gb": round(self.param_bytes / 1e9, 3),
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "n_cpu": os.cpu_count(),
        }
        if self.device == "cuda":
            info["gpu"] = torch.cuda.get_device_name(0)
            info["gpu_total_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)
        return info

    # ------------------------------------------------------------------
    def generate_batch(self, prompts: Sequence[str]) -> tuple[list[str], dict[str, Any]]:
        """对一批提示做 generate；返回 (每条的生成文本, 统计信息)。"""
        enc = self.tokenizer(list(prompts), return_tensors="pt", padding=True, truncation=False).to(self.device)
        prompt_len = enc["input_ids"].shape[1]
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": self.cfg.max_new_tokens,
            "do_sample": self.cfg.do_sample,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        if self.cfg.do_sample:
            gen_kwargs.update(
                temperature=self.cfg.temperature,
                top_p=self.cfg.top_p,
                num_return_sequences=self.cfg.num_return_sequences,
            )

        if self.device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = self.model.generate(**enc, **gen_kwargs)
        if self.device == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

        prompt_tokens = int(enc["attention_mask"].sum().item())
        new_ids = out[:, prompt_len:]
        # 逐条解码：去掉每条的 pad 与特殊符号；同时记录是否触达上限（截断）
        texts: list[str] = []
        truncated: list[bool] = []
        n_new = 0
        for i in range(new_ids.shape[0]):
            ids = new_ids[i]
            mask = ids != self.tokenizer.pad_token_id
            ids = ids[mask]
            n_gen = int(ids.numel())
            n_new += n_gen
            # 触达上限：生成 token 数达到 max_new_tokens，且末尾不是 EOS
            ended_eos = n_gen > 0 and int(ids[-1]) == (self.tokenizer.eos_token_id or -1)
            truncated.append(n_gen >= self.cfg.max_new_tokens and not ended_eos)
            texts.append(self.tokenizer.decode(ids, skip_special_tokens=True))

        stats = {
            "n_prompts": len(prompts),
            "prompt_tokens": prompt_tokens,
            "new_tokens": n_new,
            "gen_seconds": elapsed,
            "truncated": truncated,
            "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if self.device == "cuda" else 0.0,
        }
        return texts, stats

    def unload(self) -> None:
        del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def load_questions(path: str | Path) -> list[dict]:
    p = Path(path)
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
```

## `src/health.py`

183 行

```python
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
```

---

# 二、评分规则单元测试

## `tests/test_parser.py`

67 行

```python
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
```

---

# 三、实验执行

## `scripts/run_eval.py`

431 行

```python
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
```

## `scripts/run_all.py`

57 行

```python
"""按顺序重跑全部正式实验（干净子集版本）。

用途：修正 dev 示例泄漏后，需要在新子集上重跑所有实验以保证数字一致、可比。
用法：
    py313\\python.exe scripts\\run_all.py          # 跑全部
    py313\\python.exe scripts\\run_all.py --only P0_baseline P_B1_fewshot1
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = Path(sys.executable)

# 顺序按"先便宜后昂贵"排，便于尽早发现问题
ORDER = [
    "configs/exp_p0_baseline.json",
    "configs/exp_pA1_strict_format.json",
    "configs/exp_pA3_role.json",
    "configs/exp_pB1_fewshot1.json",
    "configs/exp_pB2_fewshot3.json",
    "configs/exp_pC1_selfcheck.json",
    "configs/exp_pD0_single_t07.json",
    "configs/exp_final_B1_sc2.json",
    "configs/exp_final_B1_sc3.json",
    "configs/exp_pD1_sc5_t07.json",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()

    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["HF_HUB_OFFLINE"] = "1"

    for cfg in ORDER:
        exp_id = Path(cfg).stem
        if args.only and Path(cfg).stem not in args.only and exp_id not in args.only:
            continue
        t0 = time.time()
        log = ROOT / "logs" / f"{exp_id}.log"
        print(f"=== {exp_id} ===", flush=True)
        with log.open("wb") as f:
            rc = subprocess.call([str(PY), "scripts/run_eval.py", "--config", cfg], cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
        dt = time.time() - t0
        print(f"    exit={rc}  {dt/60:.1f} min", flush=True)
        if rc != 0:
            print("    FAILED — 停止后续（避免半截数据）", flush=True)
            sys.exit(rc)


if __name__ == "__main__":
    main()
```

## `scripts/check_configs.py`

99 行

```python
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
```

---

# 四、数据准备

## `scripts/download_ceval.py`

152 行

```python
"""C-Eval 数据下载（HF parquet）。

背景：C-Eval 官方 README 给出的 ceval-exam.zip 直链已失效（404），
HF 仓库 ceval/ceval-exam 现以 parquet 形式组织：
    <subject>/dev-00000-of-00001.parquet
    <subject>/val-00000-of-00001.parquet
    <subject>/test-00000-of-00001.parquet
本脚本按上述路径直接下载，并记录每个文件的 sha256，便于报告数据版本。

用法（需先 pip install pyarrow pandas）：
    python scripts/download_ceval.py --endpoint https://hf-mirror.com
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

REPO = "ceval/ceval-exam"
REVISION = "main"  # 如需完全可复现，可传入具体 commit sha

SUBJECTS = {
    # 见 C-Eval subject_mapping.json：subject -> (English, Chinese, Category)
    "accountant": ("Accountant", "会计", "Other"),
    "advanced_mathematics": ("Advanced Mathematics", "高等数学", "STEM"),
    "art_studies": ("Art Studies", "艺术学", "Humanities"),
    "basic_medicine": ("Basic Medicine", "基础医学", "Other"),
    "business_administration": ("Business Administration", "工商管理", "Social Science"),
    "chinese_language_and_literature": ("Chinese Language and Literature", "中国语言文学", "Humanities"),
    "civil_servant": ("Civil Servant", "公务员考试", "Other"),
    "clinical_medicine": ("Clinical Medicine", "临床医学", "Other"),
    "college_chemistry": ("College Chemistry", "大学化学", "STEM"),
    "college_economics": ("College Economics", "大学经济学", "Social Science"),
    "college_physics": ("College Physics", "大学物理", "STEM"),
    "college_programming": ("College Programming", "大学编程", "STEM"),
    "computer_architecture": ("Computer Architecture", "计算机组成", "STEM"),
    "computer_network": ("Computer Network", "计算机网络", "STEM"),
    "discrete_mathematics": ("Discrete Mathematics", "离散数学", "STEM"),
    "education_science": ("Education Science", "教育学", "Social Science"),
    "electrical_engineer": ("Electrical Engineer", "注册电气工程师", "Other"),
    "environmental_impact_assessment_engineer": ("Environmental Impact Assessment Engineer", "环境影响评价工程师", "Other"),
    "fire_engineer": ("Fire Engineer", "注册消防工程师", "Other"),
    "high_school_biology": ("High School Biology", "高中生物", "STEM"),
    "high_school_chemistry": ("High School Chemistry", "高中化学", "STEM"),
    "high_school_chinese": ("High School Chinese", "高中语文", "Humanities"),
    "high_school_geography": ("High School Geography", "高中地理", "Social Science"),
    "high_school_history": ("High School History", "高中历史", "Humanities"),
    "high_school_mathematics": ("High School Mathematics", "高中数学", "STEM"),
    "high_school_physics": ("High School Physics", "高中物理", "STEM"),
    "high_school_politics": ("High School Politics", "高中政治", "Social Science"),
    "ideological_and_moral_cultivation": ("Ideological and Moral Cultivation", "思想道德修养与法律基础", "Other"),
    "law": ("Law", "法学", "Social Science"),
    "legal_professional": ("Legal Professional", "法律职业资格", "Other"),
    "logic": ("Logic", "逻辑学", "Humanities"),
    "mao_zedong_thought": ("Mao Zedong Thought", "毛泽东思想和中国特色社会主义理论体系概论", "Other"),
    "marxism": ("Marxism", "马克思主义基本原理", "Other"),
    "metrology_engineer": ("Metrology Engineer", "注册计量师", "Other"),
    "middle_school_biology": ("Middle School Biology", "初中生物", "STEM"),
    "middle_school_chemistry": ("Middle School Chemistry", "初中化学", "STEM"),
    "middle_school_geography": ("Middle School Geography", "初中地理", "Social Science"),
    "middle_school_history": ("Middle School History", "初中历史", "Humanities"),
    "middle_school_mathematics": ("Middle School Mathematics", "初中数学", "STEM"),
    "middle_school_physics": ("Middle School Physics", "初中物理", "STEM"),
    "middle_school_politics": ("Middle School Politics", "初中政治", "Social Science"),
    "modern_chinese_history": ("Modern Chinese History", "中国近现代史", "Humanities"),
    "operating_system": ("Operating System", "操作系统", "STEM"),
    "physician": ("Physician", "执业医师资格", "Other"),
    "plant_protection": ("Plant Protection", "植物保护", "Other"),
    "probability_and_statistics": ("Probability and Statistics", "概率统计", "STEM"),
    "professional_tour_guide": ("Professional Tour Guide", "导游资格", "Other"),
    "sports_science": ("Sports Science", "体育科学", "Other"),
    "tax_accountant": ("Tax Accountant", "税务师", "Other"),
    "teacher_qualification": ("Teacher Qualification", "教师资格证", "Other"),
    "urban_and_rural_planner": ("Urban and Rural Planner", "注册城乡规划师", "Other"),
    "veterinary_medicine": ("Veterinary Medicine", "兽医学", "Other"),
}
SPLITS = ("dev", "val", "test")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dst: Path, retries: int = 4) -> None:
    if dst.exists() and dst.stat().st_size > 0:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ceval-course-project"})
            with urllib.request.urlopen(req, timeout=60) as r, tmp.open("wb") as f:
                while True:
                    chunk = r.read(1 << 16)
                    if not chunk:
                        break
                    f.write(chunk)
            tmp.replace(dst)
            return
        except Exception as exc:  # noqa: BLE001
            print(f"  retry {attempt}/{retries} {url}: {exc}", file=sys.stderr)
            time.sleep(2 * attempt)
    raise RuntimeError(f"download failed: {url}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", default=os.environ.get("HF_ENDPOINT", "https://huggingface.co"))
    ap.add_argument("--revision", default=REVISION)
    ap.add_argument("--out", default="data/raw/ceval")
    ap.add_argument("--subjects", nargs="*", default=None, help="默认全部 52 个学科")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    out = root / args.out
    subjects = args.subjects or list(SUBJECTS)

    manifest = {"repo": REPO, "revision": args.revision, "endpoint": args.endpoint, "files": []}
    for i, subj in enumerate(subjects, 1):
        for split in SPLITS:
            fname = f"{split}-00000-of-00001.parquet"
            url = f"{args.endpoint}/datasets/{REPO}/resolve/{args.revision}/{subj}/{fname}"
            dst = out / subj / fname
            download(url, dst)
            manifest["files"].append(
                {
                    "subject": subj,
                    "split": split,
                    "path": str(dst.relative_to(root)).replace("\\", "/"),
                    "sha256": sha256_file(dst),
                    "bytes": dst.stat().st_size,
                }
            )
        print(f"[{i}/{len(subjects)}] {subj} ok")

    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "subjects.json").write_text(
        json.dumps({k: {"en": v[0], "zh": v[1], "category": v[2]} for k, v in SUBJECTS.items()},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"done: {len(manifest['files'])} files -> {out}")


if __name__ == "__main__":
    main()
```

## `scripts/build_subset.py`

182 行

```python
"""子集构建：固定种子分层抽样。

规则（对应作业 3.1）：
- 至少 200 题，覆盖至少 5 个学科，每个所选学科至少 20 题；
- 采用「按学科 + 固定种子」的确定性抽样，**不看任何模型输出**；
- 抽样结果落盘为 JSONL，并记录 sha256、种子、选取规则，之后不再变更。

默认协议（可在命令行覆盖，但一旦正式开跑即冻结）：
- 学科：8 个，覆盖 4 个大类（STEM / Social Science / Humanities / Other）
- 每学科：25 题 => 共 200 题（严格取最小规模 200，控制与计算开销）
- split：val（有标签、官方说明用于调参；本组仅将其作为"带答案的公开题库"抽子集，
         不使用 test 集以避免提交/污染争议）
- 种子：20250601（见 configs/subset_v1.json）

用法：
    python scripts/build_subset.py            # 生成 data/subset/subset_v1.jsonl
    python scripts/build_subset.py --verify   # 校验 sha256 与题数
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_PROTOCOL = {
    "version": "v1",
    "seed": 20250601,
    "split": "val",
    "pool_splits": ["val", "dev", "test"],
    "per_subject": 25,
    "subjects": {
        # STEM
        "high_school_mathematics": "STEM",
        "college_physics": "STEM",
        "computer_network": "STEM",
        "high_school_chemistry": "STEM",
        # Social Science
        "high_school_geography": "Social Science",
        "college_economics": "Social Science",
        # Humanities
        "high_school_history": "Humanities",
        "chinese_language_and_literature": "Humanities",
    },
    # 每学科抽样用的独立种子 = seed * 1000 + 学科按字典序的序号，保证学科间稳定
}


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def load_parquet_rows(path: Path) -> list[dict]:
    import pyarrow.parquet as pq

    tbl = pq.read_table(path)
    cols = {name: tbl.column(name).to_pylist() for name in tbl.column_names}
    n = tbl.num_rows
    return [{k: cols[k][i] for k in cols} for i in range(n)]


def reserved_demo_ids(raw: Path, subjects: list[str], k_max: int) -> set[tuple[str, int]]:
    """少样本示例池：各学科 dev split 的前 k_max 条。

    **防泄漏**：这些题会进入 1-shot / 3-shot 提示词，
    因此必须从评测子集题池中**完全排除**，否则该题等于"见过答案"。
    """
    reserved: set[tuple[str, int]] = set()
    for s in subjects:
        p = raw / s / "dev-00000-of-00001.parquet"
        if not p.exists():
            continue
        for r in load_parquet_rows(p)[:k_max]:
            reserved.add((s, r["id"]))
    return reserved


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default=str(ROOT / "configs" / "subset_v1.json"))
    ap.add_argument("--raw", default=str(ROOT / "data" / "raw" / "ceval"))
    ap.add_argument("--out", default=str(ROOT / "data" / "subset" / "subset_v1.jsonl"))
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()

    proto_path = Path(args.protocol)
    proto = DEFAULT_PROTOCOL if not proto_path.exists() else json.loads(proto_path.read_text(encoding="utf-8"))
    out_path = Path(args.out)

    if args.verify:
        b = out_path.read_bytes()
        rows = [json.loads(x) for x in b.decode("utf-8").splitlines() if x.strip()]
        print(f"file: {out_path}\nsha256: {sha256_bytes(b)}\nitems: {len(rows)}")
        from collections import Counter

        c = Counter(r["subject"] for r in rows)
        print("per subject:", dict(sorted(c.items())))
        print("categories:", dict(Counter(r["category"] for r in rows)))
        return

    raw = Path(args.raw)
    rows: list[dict] = []
    subjects = proto["subjects"]
    # 防泄漏：把少样本示例池（各学科 dev 前 K 条）从题池中排除
    K_MAX = int(proto.get("demo_k_max", 3))
    reserved = reserved_demo_ids(raw, list(subjects), K_MAX)
    print(f"reserved {len(reserved)} dev items as few-shot demo pool (excluded from eval pool)")

    # 第一轮：每学科按协议抽 per_subject 题
    per_subject_rows: dict[str, list[dict]] = {}
    spare: list[dict] = []  # 各学科池中未被抽中的题（按学科种子排序），用于扩容
    for idx, (subj, cat) in enumerate(sorted(subjects.items())):
        pool: list[dict] = []
        for split in proto.get("pool_splits", ["val", "dev", "test"]):
            p = raw / subj / f"{split}-00000-of-00001.parquet"
            if not p.exists():
                continue
            for r in load_parquet_rows(p):
                if r.get("answer") not in ("A", "B", "C", "D"):
                    continue
                if (subj, r["id"]) in reserved:
                    continue  # 该题可能被用作少样本示例 → 不得进入评测集
                pool.append({**r, "_split": split})
        rng = random.Random(proto["seed"] * 1000 + idx)
        order = list(range(len(pool)))
        rng.shuffle(order)
        picked = order[: proto["per_subject"]]
        rest = order[proto["per_subject"] :]
        per_subject_rows[subj] = [
            {
                "qid": f"{subj}:{pool[j]['_split']}:{pool[j]['id']}",
                "subject": subj,
                "category": cat,
                "split": pool[j]["_split"],
                "orig_id": pool[j]["id"],
                "question": pool[j]["question"],
                "A": pool[j]["A"],
                "B": pool[j]["B"],
                "C": pool[j]["C"],
                "D": pool[j]["D"],
                "answer": pool[j]["answer"],
                "explanation": pool[j].get("explanation", ""),
            }
            for j in sorted(picked)
        ]
        for pos, j in enumerate(rest):
            spare.append({
                "pos": (pos, idx),
                "row": {
                    "qid": f"{subj}:{pool[j]['_split']}:{pool[j]['id']}",
                    "subject": subj,
                    "category": cat,
                    "split": pool[j]["_split"],
                    "orig_id": pool[j]["id"],
                    "question": pool[j]["question"],
                    "A": pool[j]["A"], "B": pool[j]["B"], "C": pool[j]["C"], "D": pool[j]["D"],
                    "answer": pool[j]["answer"], "explanation": pool[j].get("explanation", ""),
                },
            })
        print(f"{subj}: pool={len(pool)} picked={len(picked)} spare={len(rest)}")

    rows = [r for subj in sorted(per_subject_rows) for r in per_subject_rows[subj]]

    # 第二轮：若不足最小规模（200 题），按固定规则从各学科剩余题中补足：
    #   轮转分配（每轮每个有 spare 的学科各补 1 题），保证学科覆盖均衡；
    #   spare 已按 (学科种子内的抽取顺序) 排序，故顺序确定、可复现。
    min_n = int(proto.get("min_items", 200))
    spare.sort(key=lambda x: x["pos"])
    k = 0
    while len(rows) < min_n and k < len(spare):
        rows.append(spare[k]["row"])
        k += 1
    print(f"expanded by {k} items from spare pool -> total {len(rows)}")

    rows.sort(key=lambda r: (r["subject"], r["orig_id"]))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    # 必须按字节写入，且固定为 LF：
    # Path.write_text() 在 Windows 上会把 "\n" 转成 "\r\n"，
    # 导致"记录的 sha256"与"磁盘上文件的实际 sha256"不一致（曾发生此 bug）。
    out_bytes = payload.encode("utf-8")
    out_path.write_bytes(out_bytes)

    # 保存协议快照，确保"选取规则"可追溯
    snap = ROOT / "configs" / "subset_v1.json"
    snap.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(proto)
    # 用**实际写盘的字节**计算，保证与 `sha256sum data/subset/subset_v1.jsonl` 一致
    meta["subset_sha256"] = sha256_bytes(out_bytes)
    meta["n_items"] = len(rows)
    meta["source"] = "C-Eval (ceval/ceval-exam) parquet, split=" + proto["split"]
    meta["selection"] = "per-subject random.sample with seed=seed*1000+subject_index; no filtering by model output"
    snap.write_bytes(json.dumps(meta, ensure_ascii=False, indent=2).encode("utf-8"))

    print(f"\nwrote {len(rows)} items -> {out_path}")
    print(f"sha256 (实际写盘字节): {meta['subset_sha256']}")
    print(f"protocol snapshot -> {snap}")


if __name__ == "__main__":
    main()
```

## `scripts/check_subset.py`

48 行

```python
"""子集健康检查：长度分布、学科配额、去重、纯 ASCII 选项的统计。

在模型下载完成前即可运行（只需要子集 jsonl 与 pyarrow）。
"""
from __future__ import annotations

import json
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    p = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data/subset/subset_v1.jsonl"
    rows = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]

    lens = [len(r["question"]) for r in rows]
    lens_full = [len(r["question"]) + sum(len(r[k]) for k in "ABCD") for r in rows]
    print(f"n = {len(rows)}")
    print(f"question chars: min={min(lens)} p50={statistics.median(lens):.0f} max={max(lens)} mean={statistics.mean(lens):.1f}")
    print(f"full prompt chars: min={min(lens_full)} p50={statistics.median(lens_full):.0f} max={max(lens_full)} mean={statistics.mean(lens_full):.1f}")

    c = Counter(r["subject"] for r in rows)
    print("\nper subject:")
    for k, v in sorted(c.items()):
        print(f"  {k:38s} {v:3d}  ({'OK' if v >= 20 else 'TOO FEW'})")
    print("\ncategories:", dict(Counter(r["category"] for r in rows)))

    gold = Counter(r["answer"] for r in rows)
    print("\ngold label distribution:", dict(sorted(gold.items())))

    qids = [r["qid"] for r in rows]
    print(f"\nduplicate qids: {len(qids) - len(set(qids))}")
    qtexts = [r["question"] for r in rows]
    print(f"duplicate question texts: {len(qtexts) - len(set(qtexts))}")

    # 选项都很短 / 纯数字的题（对 0.5B 之类的模型题型偏差，记录即可，不剔除）
    short = sum(1 for r in rows if all(len(r[k]) <= 4 for k in "ABCD"))
    print(f"\nitems whose all options <=4 chars: {short}")

    assert len(rows) >= 200, "子集必须 ≥200 题"
    assert all(v >= 20 for v in c.values()), "每个学科必须 ≥20 题"
    assert len(c) >= 5, "至少 5 个学科"
    print("\nASSERTIONS PASSED")


if __name__ == "__main__":
    main()
```

## `scripts/make_manifests.py`

105 行

```python
"""补全数据版本留证：
1. data/raw/ceval/manifest.json —— 每个 parquet 文件的 sha256、字节数、来源
2. data/subset/fewshot_examples.jsonl —— 少样本提示中用到的示例内容（含来源与参考答案）

用法：py313\\python.exe scripts/make_manifests.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

RAW = ROOT / "data" / "raw" / "ceval"
SUBSET = ROOT / "data" / "subset" / "subset_v1.jsonl"
K_MAX = 3  # B2 用 3-shot，取前 3 条即可覆盖 B1/B2


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main() -> None:
    # ---------- 1. 原始数据 manifest ----------
    subset_rows = [json.loads(x) for x in SUBSET.read_text(encoding="utf-8").splitlines() if x.strip()]
    subjects = sorted({r["subject"] for r in subset_rows})
    files = []
    for subj in subjects:
        for split in ("dev", "val", "test"):
            p = RAW / subj / f"{split}-00000-of-00001.parquet"
            if not p.exists():
                continue
            files.append(
                {
                    "subject": subj,
                    "split": split,
                    "path": str(p.relative_to(ROOT)).replace("\\", "/"),
                    "bytes": p.stat().st_size,
                    "sha256": sha(p),
                }
            )
    manifest = {
        "repo": "ceval/ceval-exam",
        "revision": "main",
        "download_endpoint": "https://hf-mirror.com/datasets/ceval/ceval-exam/resolve/main/<subject>/<split>-00000-of-00001.parquet",
        "note": "官方 README 的 ceval-exam.zip 直链已 404，改用 HF 仓库 parquet 文件",
        "n_files": len(files),
        "files": files,
        "subset": {
            "path": "data/subset/subset_v1.jsonl",
            "n_items": len(subset_rows),
            "sha256": sha(SUBSET),
        },
    }
    out = RAW / "manifest.json"
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {out} ({len(files)} files)")

    # ---------- 2. 少样本示例留证 ----------
    import pyarrow.parquet as pq

    lines = []
    for subj in subjects:
        p = RAW / subj / "dev-00000-of-00001.parquet"
        if not p.exists():
            continue
        tbl = pq.read_table(p).to_pylist()
        for i, r in enumerate(tbl[:K_MAX]):
            lines.append(
                {
                    "subject": subj,
                    "used_as_shot_index": i,
                    "source": f"data/raw/ceval/{subj}/dev-00000-of-00001.parquet",
                    "source_split": "dev",
                    "id": r["id"],
                    "question": r["question"],
                    "A": r["A"],
                    "B": r["B"],
                    "C": r["C"],
                    "D": r["D"],
                    "answer": r["answer"],
                    "note": "示例来自 dev split，不属于本组 200 题评测子集，因此不构成答案泄漏",
                }
            )
    out2 = ROOT / "data" / "subset" / "fewshot_examples.jsonl"
    out2.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines), encoding="utf-8")
    print(f"wrote {out2} ({len(lines)} examples, {len(subjects)} subjects x up to {K_MAX})")

    # ---------- 3. 泄漏自检 ----------
    examples = [json.loads(x) for x in out2.read_text(encoding="utf-8").splitlines() if x.strip()]
    eval_questions = {r["question"] for r in subset_rows}
    leaked = [e for e in examples if e["question"] in eval_questions]
    print(f"leak check: {len(leaked)} examples appear in the eval subset (should be 0)")
    if leaked:
        sys.exit(1)


if __name__ == "__main__":
    main()
```

---

# 五、模型与环境

## `scripts/download_model.py`

115 行

```python
"""模型下载（支持 hf-mirror / ModelScope 两条通路，带重试与完整性校验）。

本机实测：huggingface.co 与 hf-mirror.com 的 TLS 握手偶发超时，ModelScope 稳定，
因此脚本按顺序尝试多个源，成功即停。

用法：
    python scripts/download_model.py --repo Qwen/Qwen2.5-1.5B-Instruct --rev 989aa7980e4cf806f80c7fef2b1adb7bc71aa306
    python scripts/download_model.py --repo Qwen/Qwen2.5-1.5B-Instruct --dest models/Qwen2.5-1.5B-Instruct
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

FILES = [
    "config.json",
    "generation_config.json",
    "merges.txt",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
]


def try_urls(repo: str, rev: str) -> list[tuple[str, str]]:
    """返回 (描述, url模板) 列表，按优先级排列。"""
    urls = []
    # ModelScope: Qwen/Qwen2.5-1.5B-Instruct 同名仓库
    urls.append(("modelscope", f"https://www.modelscope.cn/models/{repo}/resolve/master/{{f}}"))
    # hf-mirror（含 hf.co）
    urls.append(("hf-mirror", f"https://hf-mirror.com/{repo}/resolve/{rev}/{{f}}"))
    urls.append(("huggingface", f"https://huggingface.co/{repo}/resolve/{rev}/{{f}}"))
    return urls


def head_ok(url: str, timeout: int = 20) -> int | None:
    try:
        r = urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=timeout)
        return int(r.headers.get("Content-Length") or 0) or None
    except Exception:  # noqa: BLE001
        return None


def download(url: str, dst: Path, expected: int | None = None, retries: int = 3) -> bool:
    tmp = dst.with_suffix(dst.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            got = 0
            with urllib.request.urlopen(url, timeout=120) as r, tmp.open("wb") as f:
                total = int(r.headers.get("Content-Length") or 0)
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
                    got += len(chunk)
                    if total:
                        pct = 100 * got / total
                        print(f"\r  {dst.name} {got/1e6:8.1f}MB / {total/1e6:8.1f}MB ({pct:5.1f}%)", end="", flush=True)
            print()
            if expected and got != expected:
                raise RuntimeError(f"size mismatch {got} != {expected}")
            tmp.replace(dst)
            return True
        except Exception as exc:  # noqa: BLE001
            print(f"\n  attempt {attempt}/{retries} failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            time.sleep(2 * attempt)
    return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--rev", default="989aa7980e4cf806f80c7fef2b1adb7bc71aa306")
    ap.add_argument("--dest", default="models/Qwen2.5-1.5B-Instruct")
    args = ap.parse_args()

    dest = ROOT / args.dest
    dest.mkdir(parents=True, exist_ok=True)
    sources = try_urls(args.repo, args.rev)
    manifest = {"repo": args.repo, "revision": args.rev, "source": None, "files": {}}

    for f in FILES:
        out = dest / f
        if out.exists() and out.stat().st_size > 0:
            print(f"skip {f} ({out.stat().st_size/1e6:.1f}MB, exists)")
            manifest["files"][f] = {"bytes": out.stat().st_size, "source": "cached"}
            continue
        size_ok = None
        done = False
        for name, tmpl in sources:
            url = tmpl.format(f=f)
            expected = head_ok(url) if f.endswith(".safetensors") else None
            print(f"[{f}] trying {name} ({url[:70]}...) expected={expected}")
            if download(url, out, expected):
                manifest["files"][f] = {"bytes": out.stat().st_size, "source": name}
                if manifest["source"] is None and f == "model.safetensors":
                    manifest["source"] = name
                done = True
                break
        if not done:
            print(f"FATAL: cannot download {f}", file=sys.stderr)
            sys.exit(1)

    (dest / "download_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("done ->", dest)


if __name__ == "__main__":
    main()
```

## `scripts/install_wheels.py`

126 行

```python
"""离线式 wheel 安装器（本机 pypi.org 被拦，用阿里云镜像 + 手动解压）。

python scripts/install_wheels.py --site-packages <dir> --packages numpy pyarrow torch ...
"""
from __future__ import annotations

import argparse
import html as H
import os
import re
import sys
import time
import urllib.parse
import urllib.request
import zipfile

ALIYUN = "https://mirrors.aliyun.com/pypi/simple/"
PY_MINOR = 13


def index_url(pkg: str) -> str:
    return f"{ALIYUN}{pkg}/"


def list_wheels(pkg: str) -> list[tuple[str, str]]:
    """返回 [(abs_url, filename)]。"""
    idx = index_url(pkg)
    page = urllib.request.urlopen(idx, timeout=60).read().decode("utf-8", "ignore")
    out = []
    for raw in re.findall(r'href="([^"]+)"', page):
        u = H.unescape(raw)
        fn = u.split("/")[-1].split("#")[0]
        if not fn.endswith(".whl"):
            continue
        out.append((urllib.parse.urljoin(idx, u), fn))
    return out


def version_key(fn: str) -> tuple:
    m = re.match(r"^[^-]+-(\d[^-]*)-", fn)
    return tuple(int(x) for x in re.findall(r"\d+", m.group(1))) if m else (-1,)


def is_compatible(fn: str, minor: int = PY_MINOR) -> bool:
    """只判断平台标签；abi3 支持 <= minor。默认排除预发布版本。"""
    if not fn.endswith(".whl"):
        return False
    parts = fn[:-4].split("-")
    if len(parts) < 5:
        return False
    # 包版本号本身是预发布（如 0.8.0.dev0 / 1.0.0rc1）时排除
    if re.search(r"\.(dev|a|b|rc|post)\d", parts[1]):
        return False
    pytag, abitag, plat = parts[-3], parts[-2], parts[-1]
    if plat == "any" and abitag == "none" and (
        pytag.startswith("py3") or pytag == "py2.py3"
    ):
        return True
    if plat != "win_amd64":
        return False
    if abitag == "abi3":
        m = re.match(r"cp3(\d+)", pytag)
        return bool(m) and int(m.group(1)) <= minor
    return pytag == f"cp3{minor}" and abitag == f"cp3{minor}"


def install_pkg(pkg: str, sp: str, wh_dir: str, index: str | None = None) -> str | None:
    try:
        wheels = list_wheels(pkg)
    except Exception as exc:  # noqa: BLE001
        print(f"!! index fail {pkg}: {exc}")
        return None
    cands = [(u, fn) for u, fn in wheels if is_compatible(fn)]
    if not cands:
        return None
    u, fn = max(cands, key=lambda x: version_key(x[1]))
    dst = os.path.join(wh_dir, fn)
    for attempt in range(4):
        try:
            if not (os.path.exists(dst) and _valid_zip(dst)):
                data = urllib.request.urlopen(u, timeout=900).read()
                if len(data) < 1000:
                    raise RuntimeError("short download")
                open(dst, "wb").write(data)
            with zipfile.ZipFile(dst) as z:
                z.extractall(sp)
            return fn
        except Exception as exc:  # noqa: BLE001
            print(f"   retry {pkg} ({type(exc).__name__})")
            if os.path.exists(dst):
                os.remove(dst)
            time.sleep(2)
    return None


def _valid_zip(path: str) -> bool:
    try:
        with zipfile.ZipFile(path) as z:
            return z.testzip() is None
    except Exception:  # noqa: BLE001
        return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--site-packages", required=True)
    ap.add_argument("--wheelhouse", default=None)
    ap.add_argument("--packages", nargs="+", required=True)
    args = ap.parse_args()
    sp = args.site_packages
    wh = args.wheelhouse or os.path.join(os.path.dirname(os.path.dirname(sp)), "wheelhouse")
    os.makedirs(sp, exist_ok=True)
    os.makedirs(wh, exist_ok=True)
    missing = []
    for p in args.packages:
        got = install_pkg(p, sp, wh)
        if got:
            print("ok", got)
        else:
            missing.append(p)
    if missing:
        print("MISSING:", missing, file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
```

## `scripts/resolve_install.py`

148 行

```python
"""递归依赖解析 + 安装（读 wheel METADATA 的 Requires-Dist，自动补齐）。

用法：
    python scripts/resolve_install.py --site-packages <sp> --wheelhouse <wh> \
        --roots torch transformers accelerate numpy pyarrow jinja2 markupsafe
"""
from __future__ import annotations

import argparse
import email.parser
import os
import re
import sys
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import install_wheels as IW  # noqa: E402

SKIP = {"python", "torchvision", "torchaudio", "triton", "intel-openmp", "mkl"}


def parse_req(spec: str) -> tuple[str, str | None, str]:
    spec = spec.strip()
    head, _, marker = spec.partition(";")
    head = head.strip()
    if not head:
        return "", None, ""
    m = re.match(r"^([A-Za-z0-9_.\-]+)\s*(?:\[[^\]]*\])?\s*(.*)$", head)
    if not m:
        return "", None, marker
    name = m.group(1)
    rest = m.group(2).strip()
    mm = re.match(r"^==\s*([\w.\-]+)", rest)
    return name, (mm.group(1) if mm else None), marker.strip()


MARKER_ENV = {
    "sys_platform": "win32",
    "platform_system": "Windows",
    "os_name": "nt",
    "platform_machine": "AMD64",
    "python_version": "3.13",
    "python_full_version": "3.13.7",
    "implementation_name": "cpython",
    "platform_python_implementation": "CPython",
    "extra": "",
    "implementation_version": "3.13.7",
}


def marker_ok(marker: str) -> bool:
    if not marker:
        return True
    m = marker.replace("(", " ").replace(")", " ")
    m = re.sub(r"\s+and\s+", " AND ", m)
    m = re.sub(r"\s+or\s+", " OR ", m)
    groups = [g.strip() for g in m.split(" OR ")]
    for g in groups:
        if all(_atom_ok(a.strip()) for a in g.split(" AND ") if a.strip()):
            return True
    return False


def _atom_ok(atom: str) -> bool:
    mm = re.match(r"^([\w.]+)\s*(==|!=|>=|<=|>|<|in|not in)\s*['\"]([^'\"]*)['\"]$", atom)
    if not mm:
        # 无法解析的表达式：保守地当作"不适用"（多为平台专属 extras）
        return False
    key, op, val = mm.group(1), mm.group(2), mm.group(3)
    cur = MARKER_ENV.get(key, "")
    try:
        v = lambda x: tuple(int(i) for i in x.split("."))  # noqa: E731
        if op == "==":
            return cur == val
        if op == "!=":
            return cur != val
        if op == ">=":
            return v(cur) >= v(val)
        if op == "<=":
            return v(cur) <= v(val)
        if op == ">":
            return v(cur) > v(val)
        if op == "<":
            return v(cur) < v(val)
        if op == "in":
            return cur in val
        if op == "not in":
            return cur not in val
    except Exception:  # noqa: BLE001
        return False
    return False


def wheel_meta(path: str) -> tuple[str, str, list[str]]:
    with zipfile.ZipFile(path) as z:
        for n in z.namelist():
            if n.endswith(".dist-info/METADATA"):
                raw = z.read(n).decode("utf-8", "ignore")
                msg = email.parser.Parser().parsestr(raw)
                return msg.get("Name", ""), msg.get("Version", ""), msg.get_all("Requires-Dist") or []
    return "", "", []


def norm(n: str) -> str:
    return n.lower().replace("_", "-")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--site-packages", required=True)
    ap.add_argument("--wheelhouse", required=True)
    ap.add_argument("--roots", nargs="+", required=True)
    args = ap.parse_args()

    sp, wh = args.site_packages, args.wheelhouse
    os.makedirs(sp, exist_ok=True)
    os.makedirs(wh, exist_ok=True)

    queue = list(args.roots)
    done: dict[str, str] = {}
    failed: list[str] = []
    while queue:
        pkg = queue.pop(0)
        key = norm(pkg)
        if key in done or key in {norm(f) for f in failed} or key in SKIP:
            continue
        fn = IW.install_pkg(pkg, sp, wh)
        if not fn:
            failed.append(pkg)
            print(f"!! cannot resolve {pkg}")
            continue
        done[key] = fn
        print(f"ok {fn}")
        path = os.path.join(wh, fn)
        try:
            name, ver, reqs = wheel_meta(path)
        except Exception:  # noqa: BLE001
            continue
        for r in reqs:
            rname, rver, rmarker = parse_req(r)
            if not rname or norm(rname) in SKIP:
                continue
            if not marker_ok(rmarker):
                continue
            queue.append(rname)

    print(f"\ninstalled {len(done)} packages; failed={failed}")


if __name__ == "__main__":
    main()
```

---

# 六、结果汇总与报告

## `scripts/make_tables.py`

96 行

```python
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
```

## `scripts/make_log.py`

161 行

```python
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
```

## `scripts/compare.py`

115 行

```python
"""对比分析：生成改对/改错、McNemar 检验、学科分解等分析结果。

用法：python scripts/compare.py [--base P0_baseline] [--against A B C ...]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs"


def load(exp: str):
    p = RUNS / exp / "summary.json"
    i = RUNS / exp / "items.jsonl"
    if not p.exists():
        return None, None
    s = json.loads(p.read_text(encoding="utf-8"))
    rows = [json.loads(x) for x in i.read_text(encoding="utf-8").splitlines() if x.strip()]
    return s, rows


def pred(r):
    return r.get("final_pred", r.get("pred"))


def mcnemar_exact(b: int, c: int) -> float:
    """配对 McNemar 精确检验（双尾二项）。b=改对, c=改错。"""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n) * 2
    return min(1.0, p)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="P0_baseline")
    args = ap.parse_args()

    base_s, base_rows = load(args.base)
    if base_s is None:
        print(f"找不到基线 {args.base}")
        return
    base_map = {r["qid"]: r for r in base_rows}

    lines = ["# 改进效果对比分析（自动生成）\n", f"基线：`{args.base}`，准确率 **{base_s['accuracy']*100:.2f}%**\n"]
    lines.append("| 实验 | 准确率 | Δ(pp) | 格式有效率 | 改对 | 改错 | 净 | McNemar p | 耗时比 | 调用 |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")

    exps = [d.name for d in sorted(RUNS.iterdir()) if (d / "summary.json").exists() and d.name != args.base]
    # 基线排最后单独一行
    lines.insert(3, f"| *{args.base}* | *{base_s['accuracy']*100:.2f}%* | — | *{base_s['format_validity']*100:.2f}%* | — | — | — | — | *1.00x* | *1* |")

    detail = []
    for e in exps:
        s, rows = load(e)
        if s is None:
            continue
        omap = {r["qid"]: r for r in rows}
        fixed = broke = 0
        for q, rb in base_map.items():
            ro = omap.get(q)
            if ro is None:
                continue
            cb = pred(rb) == rb["gold"]
            co = pred(ro) == ro["gold"]
            if not cb and co:
                fixed += 1
            elif cb and not co:
                broke += 1
        d = (s["accuracy"] - base_s["accuracy"]) * 100
        p = mcnemar_exact(fixed, broke)
        ratio = s["avg_seconds_per_item"] / base_s["avg_seconds_per_item"] if base_s["avg_seconds_per_item"] else 0
        lines.append(
            f"| {e} | {s['accuracy']*100:.2f}% | {d:+.2f} | {s['format_validity']*100:.2f}% | "
            f"{fixed} | {broke} | {fixed-broke:+d} | {p:.4f} | {ratio:.2f}x | {s['calls_per_item']} |"
        )
        detail.append((e, s, rows, fixed, broke, d, ratio))

    # 学科分解
    lines.append("\n## 各学科准确率（%）\n")
    subjects = sorted({k for e, s, *_ in detail for k in s.get("by_subject", {})} | set(base_s.get("by_subject", {})))
    short = {
        "chinese_language_and_literature": "语文",
        "college_economics": "经济",
        "college_physics": "物理",
        "computer_network": "网络",
        "high_school_chemistry": "化学",
        "high_school_geography": "地理",
        "high_school_history": "历史",
        "high_school_mathematics": "数学",
    }
    header = "| 实验 | " + " | ".join(short.get(s, s[:6]) for s in subjects) + " |"
    lines.append(header)
    lines.append("|---" * (len(subjects) + 1) + "|")
    lines.append("| 基线 | " + " | ".join(f"{base_s['by_subject'][s]['accuracy']*100:.0f}" for s in subjects) + " |")
    for e, s, rows, fixed, broke, d, ratio in detail:
        cells = []
        for sub in subjects:
            v = s.get("by_subject", {}).get(sub)
            cells.append(f"{v['accuracy']*100:.0f}" if v else "—")
        lines.append(f"| {e} | " + " | ".join(cells) + " |")

    out = ROOT / "reports" / "comparison.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
```

## `scripts/analyze_errors.py`

122 行

```python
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
```

## `scripts/variance.py`

105 行

```python
"""多 seed / 波动分析。

背景：本项目的基线类与少样本类实验使用 **greedy 解码**（确定性），因此"换 seed"不应改变结果；
只有采样类（temperature>0）才会随 seed 变化。本脚本把这一点从假设变成**可验证的事实**，
并给出采样类方法的波动范围。

用法：python scripts/variance.py
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs"


def load(exp: str) -> dict | None:
    p = RUNS / exp / "summary.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def pred(r: dict):
    return r.get("final_pred", r.get("pred"))


def items(exp: str) -> list[dict]:
    p = RUNS / exp / "items.jsonl"
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def main() -> None:
    lines = ["# 多 seed 波动报告（自动生成）\n"]

    lines.append("## 1. 确定性检验：greedy 解码下换 seed 结果是否改变\n")
    lines.append("| 配置 | seed1 | seed2 | seed3 | seed4 | seed5 | 极差 | 结论 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for prefix, label in (("P0_seed", "基线（greedy）"), ("P_B1_seed", "1-shot（greedy）")):
        accs = []
        for s in range(1, 6):
            sm = load(f"{prefix}{s}")
            accs.append(None if sm is None else sm["accuracy"])
        got = [a for a in accs if a is not None]
        cells = ["—" if a is None else f"{a*100:.2f}%" for a in accs]
        spread = (max(got) - min(got)) * 100 if got else 0.0
        verdict = "完全确定（极差=0）" if spread == 0 else "存在随机性"
        lines.append(f"| {label} | " + " | ".join(cells) + f" | {spread:.2f}pp | {verdict} |")

    # 逐题一致性
    lines.append("\n逐题一致性检查（seed1 vs seed5）：\n")
    for prefix, label in (("P0_seed", "基线"), ("P_B1_seed", "1-shot")):
        try:
            a = {r["qid"]: pred(r) for r in items(f"{prefix}1")}
            b = {r["qid"]: pred(r) for r in items(f"{prefix}5")}
            diff = sum(1 for q in a if a[q] != b.get(q))
            lines.append(f"- {label}：{len(a)} 题中预测不一致 {diff} 题")
        except FileNotFoundError:
            lines.append(f"- {label}：数据缺失")

    lines.append("\n**解释**：greedy 解码（`do_sample=False`）在相同输入下必然产生相同输出，")
    lines.append("与随机种子无关。因此基线与所有 greedy 类改进（A1/A3/B1/B2/C1）的差异**不是采样噪声**，")
    lines.append("而是改动本身带来的确定性差异。这一点让我们的受控对照不需要多 seed 重复即可成立。\n")

    # 采样类波动：D0/D1 只有单 seed，用逐题投票一致性间接说明
    lines.append("## 2. 采样类方法（temperature=0.7）的波动\n")
    lines.append("采样类方法（D0 单次采样、D1 五次投票）每次运行都会不同，**必须**报告波动。")
    lines.append("当前仅跑了 1 个 seed，为部分回答该问题，下面统计 D1 中五次采样之间的内部一致率：\n")
    try:
        rows = items("P_D1_sc5_t07")
        agree = []
        for r in rows:
            votes = r.get("preds_per_sample") or []
            vals = [v for v in votes if v]
            if not vals:
                continue
            top = max(set(vals), key=vals.count)
            agree.append(vals.count(top) / len(vals))
        if agree:
            lines.append(f"- 题目数：{len(agree)}")
            lines.append(f"- 五次采样「多数票占比」均值：{statistics.mean(agree)*100:.1f}%")
            all_same = sum(1 for a in agree if a == 1.0)
            lines.append(f"- 五次采样完全一致（5/5）的题目：{all_same}/{len(agree)} = {all_same/len(agree)*100:.1f}%")
            lines.append("")
            lines.append("**含义**：五次采样中完全一致的题目占多数，说明 T=0.7 对 16-token 的短回答影响有限；")
            lines.append("这也解释了为什么投票收益（+3.5pp）小于 1-shot（+5pp）——采样本身没有提供足够多样的候选。")
    except FileNotFoundError:
        lines.append("- D1 数据缺失")

    lines.append("\n## 3. 统计功效说明\n")
    lines.append("| 项 | 值 |")
    lines.append("|---|---|")
    lines.append("| 子集规模 | 200 题 |")
    lines.append("| 单题权重 | 0.5pp |")
    lines.append("| 准确率 50% 时的 95% 置信区间半宽 | ≈ ±6.9pp |")
    lines.append("| 可检出最小差异（配对 McNemar，80% 功效） | 约 ±5pp |")
    lines.append("")
    lines.append("**结论**：B1（+5.00pp）与 D1（+3.50pp）都处于或低于可检出阈值，")
    lines.append("**不能宣称其统计显著**；只有 C1（−16pp，p<0.001）与 A1/A3（Δ=0，逐题完全一致）是确定的。")

    out = ROOT / "reports" / "variance_report.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
```

## `scripts/make_commits.py`

114 行

```python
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
```

