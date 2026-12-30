"""在本机 GPU 上用 Qwen 做六道 C-Eval 验证题。"""
import csv
import json
import os
import re
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ["HF_HOME"] = str(ROOT / "cache")
os.environ["HF_HUB_DISABLE_XET"] = "1"

import psutil
import requests
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
SUBJECTS = {"high_school_history": "高中历史", "high_school_geography": "高中地理"}
LIMIT = 48
MIB = 1024 ** 2


def questions():
    path = ROOT / "data" / "试跑六题.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for subject, name in SUBJECTS.items():
        response = requests.get("https://datasets-server.huggingface.co/rows", params={
            "dataset": "ceval/ceval-exam", "config": subject, "split": "val",
            "offset": 0, "length": 3
        }, timeout=60)
        response.raise_for_status()
        items = response.json()["rows"]
        if len(items) != 3:
            raise ValueError("下载题数不正确，请检查数据来源。")
        for item in items:
            row = item["row"]
            if row["answer"] not in list("ABCD"):
                raise ValueError("题目缺少有效标准答案。")
            rows.append(dict(row, subject=subject, 学科=name, 来源=response.url))
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)
    return rows


def make_prompt(row):
    options = "\n".join(f"{key}. {row[key]}" for key in "ABCD")
    return f"请回答下面的单项选择题。只输出一行“最终答案：X”，X 为 A、B、C 或 D。\n{row['question']}\n{options}"


def extract(raw):
    lines = raw.strip().splitlines()
    match = re.fullmatch(r"最终答案\s*[：:]\s*([ABCD])\s*[。.]?", lines[-1].strip()) if lines else None
    return match.group(1) if match else ""


def evaluate():
    if not torch.cuda.is_available():
        raise RuntimeError("当前 Python 无法使用 GPU。请用项目目录里的“开始试跑.cmd”启动。")
    print("显卡", torch.cuda.get_device_name(0))
    print("正在读取高中历史、地理各 3 道题……")
    rows = questions()
    print("正在准备模型，首次运行需要联网下载约 1 GB……")
    model_dir = ROOT / "models" / MODEL.split("/")[1]
    required = ["config.json", "generation_config.json", "model.safetensors", "tokenizer.json",
                "tokenizer_config.json", "merges.txt", "vocab.json"]
    if not all((model_dir / name).is_file() for name in required):
        snapshot_download(MODEL, local_dir=str(model_dir), allow_patterns=required)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, torch_dtype=torch.float16, local_files_only=True
    ).to("cuda").eval()
    out = ROOT / "results" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    records = []
    process = psutil.Process()
    with (out / "逐题结果.csv").open("w", encoding="utf-8-sig", newline="") as file:
        for i, row in enumerate(rows, 1):
            torch.cuda.synchronize()
            start = time.perf_counter()
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": make_prompt(row)}], tokenize=False, add_generation_prompt=True)
            inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
            with torch.inference_mode():
                output = model.generate(**inputs, do_sample=False, max_new_tokens=LIMIT)
            tokens = output[0, inputs.input_ids.shape[1]:].tolist()
            raw = tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            chosen = extract(raw)
            elapsed = time.perf_counter() - start
            correct = chosen == row["answer"]
            record = dict(学科=row["学科"], 数据划分="val", 题号=row["id"], 完整输入=prompt,
                          模型原话=raw, 提取选项=chosen, 标准答案=row["answer"], 答对=int(correct),
                          格式有效=int(bool(chosen)), 耗时秒=round(elapsed, 4), 输出token数=len(tokens),
                          达到长度上限=int(len(tokens) == LIMIT))
            if i == 1:
                writer = csv.DictWriter(file, fieldnames=list(record))
                writer.writeheader()
            writer.writerow(record)
            file.flush()
            records.append(record)
            print(f"[{i}/{len(rows)}] {row['学科']}  模型原话 {raw!r}\n"
                  f"提取 {chosen or '格式无效'}  标准 {row['answer']}  {'答对' if correct else '答错'}  {elapsed:.2f} 秒")
    total = sum(r["耗时秒"] for r in records)
    count = len(records)
    summary = [
        f"模型 {MODEL}，设备 {torch.cuda.get_device_name(0)}，精度 FP16，贪心生成，最多 {LIMIT} 个新 token",
        f"答对 {sum(r['答对'] for r in records)}/{count}，格式有效 {sum(r['格式有效'] for r in records)}/{count}",
        f"逐题处理总耗时 {total:.2f} 秒，平均每题 {total/count:.2f} 秒",
        f"按本次平均速度估算，200 题单轮约 {total/count*200/60:.1f} 分钟（不含下载和加载）",
        f"PyTorch 已分配显存峰值 {torch.cuda.max_memory_allocated()/MIB:.0f} MiB",
        f"PyTorch 显存预留峰值 {torch.cuda.max_memory_reserved()/MIB:.0f} MiB",
        f"Python 进程系统内存峰值 {process.memory_info().peak_wset/MIB:.0f} MiB",
    ]
    for name in SUBJECTS.values():
        subset = [r for r in records if r["学科"] == name]
        summary.append(f"{name}答对 {sum(r['答对'] for r in subset)}/{len(subset)}")
    (out / "试跑汇总.txt").write_text("\n".join(summary), encoding="utf-8-sig")
    print("\n" + "\n".join(summary))
    print("结果保存在", out)


if __name__ == "__main__":
    evaluate()
