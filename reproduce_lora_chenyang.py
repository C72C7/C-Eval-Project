"""陈阳复跑高梓淦改进七 LoRA —— 独立脚本版。
依据 Qwen15B_4.ipynb 原逻辑；因本机 GTX 1660 Ti (Turing) 不支持 BF16，改用 FP16 等价复跑。
训练配置（种子42/3轮/rank4/alpha8/lr1e-4/20题）与评测协议与原 Notebook 一致。
"""
import csv
import hashlib
import json
import os
import random
import sys
import time
import unicodedata
from collections import Counter
from datetime import datetime
from pathlib import Path

# 脚本与 data/、results/、run_eval.py 同处提交包根目录，ROOT 即脚本所在目录
ROOT = Path(__file__).resolve().parent
os.environ["HF_HOME"] = str(ROOT / "cache")
os.environ["HF_HUB_DISABLE_XET"] = "1"
sys.path.insert(0, str(ROOT))

import torch
import transformers
from huggingface_hub import snapshot_download
from torch import nn

import run_eval as ev

ev.MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
REQUIRED = ["config.json", "generation_config.json", "model.safetensors",
            "tokenizer.json", "tokenizer_config.json", "merges.txt", "vocab.json"]

# ---- 1. 模型获取与校验 ----
model_dir = ROOT / "models" / "Qwen2.5-1.5B-Instruct"
if not all((model_dir / p).is_file() for p in REQUIRED):
    print("下载模型权重 revision", REVISION, flush=True)
    snapshot_download(ev.MODEL, revision=REVISION, local_dir=str(model_dir), allow_patterns=REQUIRED)

sha_file = ROOT / "模型文件SHA256.txt"
expected = {}
for line in sha_file.read_text(encoding="utf-8").splitlines():
    parts = line.split()
    if len(parts) == 2:
        expected[Path(parts[1]).name] = parts[0]
for name in REQUIRED:
    h = hashlib.sha256((model_dir / name).read_bytes()).hexdigest()
    got = expected.get(name)
    if got and h != got:
        raise SystemExit(f"模型文件 SHA256 不符: {name}\n期望 {got}\n实际 {h}")
print("模型文件 SHA256 校验通过", flush=True)

# ---- 2. 固定考卷校验 ----
exam = ROOT / "data" / "正式考卷200题"
manifest = json.loads((exam / "抽题记录.json").read_text(encoding="utf-8"))
for filename, want in manifest["SHA256"].items():
    assert hashlib.sha256((exam / filename).read_bytes()).hexdigest() == want, filename

def read_csv(name):
    with (exam / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

rows = read_csv("正式考卷.csv")
answers = {(r["subject"], r["id"]): r["answer"] for r in read_csv("标准答案.csv")}
assert len(rows) == len(answers) == 200
assert {(r["subject"], r["id"]) for r in rows} == set(answers)
print("已核对固定考卷和答案，共 200 题", flush=True)

# ---- 3. 训练数据（卷外 20 题）----
seed, epochs, rank, alpha, lr = 42, 3, 4, 8, 0.0001
transformers.set_seed(seed)
tokenizer = ev.AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
samples = []
for name in ["正式卷同科例题10道.csv", "正式卷同科第二道例题.csv"]:
    with (ROOT / "data" / name).open(encoding="utf-8-sig", newline="") as f:
        samples.extend(csv.DictReader(f))

def stem(row):
    return "".join(unicodedata.normalize("NFKC", row["question"]).split())

with (ROOT / "data" / "备用考卷200题" / "备用考卷.csv").open(encoding="utf-8-sig", newline="") as f:
    held_out = {stem(r) for r in rows} | {stem(r) for r in csv.DictReader(f)}
assert Counter(s["subject"] for s in samples) == {s: 2 for s in manifest["学科"]}
assert len({stem(s) for s in samples}) == 20
assert all(stem(s) not in held_out and s["split"] == "dev" and s["answer"] in list("ABCD") for s in samples)

training = []
for s in samples:
    msgs = [{"role": "user", "content": ev.make_prompt(s)}]
    prefix = tokenizer.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True)
    full = tokenizer.apply_chat_template(
        msgs + [{"role": "assistant", "content": "最终答案：" + s["answer"]}], tokenize=True)
    assert full[:len(prefix)] == prefix
    ids = torch.tensor([full])
    labels = ids.clone()
    labels[:, :len(prefix)] = -100
    training.append((ids, labels))
print("训练题数", len(training), "最长序列", max(x.shape[1] for x, y in training), "tokens", flush=True)

# ---- 4. 模型加载（FP16 适配 Turing）----
assert torch.cuda.is_available(), "需要 CUDA GPU"
device_name = torch.cuda.get_device_name(0)
# GTX 1660 Ti 为 Turing(sm_75)，原生不支持 BF16；torch 报 bf16=True 但运算不可靠，强制 FP16
dtype = torch.float16
prec = "FP16"
print("设备", device_name, "精度", prec, flush=True)
model = ev.AutoModelForCausalLM.from_pretrained(
    model_dir, local_files_only=True, torch_dtype=dtype).to("cuda").eval()

class LoRALinear(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.original = original
        self.A = nn.Linear(original.in_features, rank, bias=False, device="cuda", dtype=torch.float32)
        self.B = nn.Linear(rank, original.out_features, bias=False, device="cuda", dtype=torch.float32)
        nn.init.zeros_(self.B.weight)

    def forward(self, x):
        delta = self.B(self.A(x.float())) * (alpha / rank)
        return self.original(x) + delta.to(x.dtype)

model.requires_grad_(False)
targets = []
for layer in model.model.layers:
    for name in ["q_proj", "v_proj"]:
        wrapped = LoRALinear(getattr(layer.self_attn, name))
        setattr(layer.self_attn, name, wrapped)
        targets.append((layer.self_attn, name, wrapped))
params = [v for v in model.parameters() if v.requires_grad]
print("可训练参数", sum(v.numel() for v in params), flush=True)

out = ROOT / "results" / "1.5B_LoRA20题" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
out.mkdir(parents=True)
config = dict(模型=ev.MODEL, 复跑人="陈阳", 原方案负责人="高梓淦", 种子=seed,
              训练轮数=epochs, 学习率=lr, 秩=rank, alpha=alpha,
              目标层=["q_proj", "v_proj"], 批大小=1, 训练题数=len(samples),
              训练题编号=[(s["subject"], s["id"]) for s in samples],
              优化器="AdamW", 权重衰减=0, 梯度裁剪=1,
              可训练参数=sum(v.numel() for v in params),
              设备=device_name, 精度=prec,
              原设备="NVIDIA GeForce RTX 3050 Laptop GPU", 原精度="BF16",
              差异说明="本机 GTX 1660 Ti 为 Turing 架构，不支持 BF16，改用 FP16；其余配置与原 Notebook 一致")
(out / "训练配置.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

# ---- 5. 训练 ----
optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0)
rng = random.Random(seed)
model.train()
torch.cuda.reset_peak_memory_stats()
start = time.perf_counter()
history = []
for epoch in range(epochs):
    order = list(range(len(training)))
    rng.shuffle(order)
    for i in order:
        ids, labels = training[i]
        optimizer.zero_grad(set_to_none=True)
        loss = model(input_ids=ids.cuda(), labels=labels.cuda(), use_cache=False).loss
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        history.append(dict(epoch=epoch + 1, 样本=i, loss=loss.item()))
    avg = sum(r["loss"] for r in history[-20:]) / min(20, len(history))
    print("轮次", epoch + 1, "平均 loss", round(avg, 4), flush=True)
config.update(训练耗时秒=time.perf_counter() - start,
              训练显存峰值MiB=torch.cuda.max_memory_allocated() / ev.MIB)
(out / "训练配置.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
with (out / "训练记录.csv").open("w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=["epoch", "样本", "loss"])
    w.writeheader()
    w.writerows(history)

# ---- 6. 保存适配器并合并 ----
with (out / "adapter.pt.tmp").open("wb") as f:
    torch.save({k: v.detach().cpu() for k, v in model.named_parameters() if v.requires_grad}, f)
(out / "adapter.pt.tmp").replace(out / "adapter.pt")
with torch.no_grad():
    for parent, name, layer in targets:
        delta = (layer.B.weight @ layer.A.weight) * (alpha / rank)
        layer.original.weight.copy_(layer.original.weight.float() + delta)
        setattr(parent, name, layer.original)
model.eval()
print("训练完成，开始正式卷评测。", flush=True)

# ---- 7. 200 题评测 ----
records = []
torch.cuda.reset_peak_memory_stats()
with (out / "逐题结果.csv").open("w", newline="", encoding="utf-8-sig") as file:
    for i, row in enumerate(rows, 1):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": ev.make_prompt(row)}],
            tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
        with torch.inference_mode():
            output = model.generate(**inputs, do_sample=False, max_new_tokens=ev.LIMIT)
        tokens = output[0, inputs.input_ids.shape[1]:].tolist()
        raw = tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        assert raw.strip() and set(raw.strip()) != {"!"}, f"异常生成，停止于第 {i} 题"
        choice = ev.extract(raw)
        elapsed = time.perf_counter() - t0
        answer = answers[(row["subject"], row["id"])]
        record = dict(序号=i, 学科=row["学科"], subject=row["subject"], split=row["split"],
                      id=row["id"], 完整输入=prompt, 模型原话=raw, 提取选项=choice,
                      标准答案=answer, 答对=int(choice == answer), 格式有效=int(bool(choice)),
                      耗时秒=elapsed, 输出token数=len(tokens),
                      达到长度上限=int(len(tokens) == ev.LIMIT))
        if i == 1:
            writer = csv.DictWriter(file, fieldnames=list(record))
            writer.writeheader()
        writer.writerow(record)
        file.flush()
        records.append(record)
        if i % 20 == 0:
            print(f"已完成 {i}/{len(rows)} 题", flush=True)

assert len(records) == 200
# ---- 8. 汇总 ----
from collections import defaultdict
by_subject = {}
for r in records:
    d = by_subject.setdefault(r["学科"], [0, 0, 0, 0])
    d[0] += 1
    d[1] += r["答对"]
    d[2] += r["格式有效"]
with (out / "各科成绩.csv").open("w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["学科", "题数", "答对", "准确率", "格式有效率"])
    for k, v in by_subject.items():
        w.writerow([k, v[0], v[1], round(v[1] / v[0], 6), round(v[2] / v[0], 6)])

stats = dict(实验编号=out.name, 复跑人="陈阳", 原方案负责人="高梓淦",
             数据版本=manifest["版本"], 模型=ev.MODEL, 显卡=device_name,
             torch版本=str(torch.__version__), transformers版本=transformers.__version__,
             精度=prec, 原精度="BF16", 生成方式="贪心", 最大生成长度=ev.LIMIT,
             调用次数=len(records), 答对题数=sum(r["答对"] for r in records),
             总体准确率=sum(r["答对"] for r in records) / 200,
             格式有效率=sum(r["格式有效"] for r in records) / 200,
             达到长度上限比例=sum(r["达到长度上限"] for r in records) / 200,
             输出token总数=sum(r["输出token数"] for r in records),
             逐题总耗时秒=sum(r["耗时秒"] for r in records),
             平均单题秒=sum(r["耗时秒"] for r in records) / 200,
             已分配显存峰值MiB=torch.cuda.max_memory_allocated() / ev.MIB,
             预留显存峰值MiB=torch.cuda.max_memory_reserved() / ev.MIB)
(out / "微调汇总.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
with (out / "1.5B汇总.csv").open("w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["方案", "答对", "准确率", "格式有效率", "耗时秒"])
    w.writerow(["LoRA复跑", stats["答对题数"], stats["总体准确率"],
                stats["格式有效率"], stats["逐题总耗时秒"]])

print("=" * 50, flush=True)
print("运行编号:", out.name, flush=True)
print("答对:", stats["答对题数"], "/200", flush=True)
print("逐题日志:", out / "逐题结果.csv", flush=True)
print("=" * 50, flush=True)
