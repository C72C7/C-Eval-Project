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
