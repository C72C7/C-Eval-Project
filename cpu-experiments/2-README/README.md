# C-Eval 基准上的小语言模型评测、改进与消融分析

课程课题：用 C-Eval 中文选择题基准，评测 Qwen2.5-1.5B-Instruct，做提示与推理策略的受控改进。

本仓库包含全部代码、配置、数据子集、逐题记录与报告。所有数字均来自本组在本机的实际运行。

---

## 目录

1. [项目速览](#1-项目速览)
2. [模型获取](#2-模型获取)
3. [数据准备](#3-数据准备)
4. [硬件与软件要求](#4-硬件与软件要求)
5. [基线命令](#5-基线命令)
6. [改进命令](#6-改进命令)
7. [评分命令](#7-评分命令)
8. [目录结构](#8-目录结构)
9. [结果与结论](#9-结果与结论)
10. [已知问题](#10-已知问题)

---

## 1. 项目速览

| 项 | 内容 |
|---|---|
| 基准 | C-Eval（中文四选一），本组自选 200 题子集 |
| 模型 | Qwen2.5-1.5B-Instruct |
| 运行 | CPU，float32，单题约 5 秒 |
| 基线 | 53.00%（200 题） |
| 最优改进 | 1-shot 示例，57.50%（+4.50pp，1.14 倍耗时） |
| 关键负面结果 | 一轮自检 −9.00pp（唯一统计显著） |

结果只对本子集成立，不宣称是完整 C-Eval 成绩。

---

## 2. 模型获取

### 2.1 模型信息

| 项 | 值 |
|---|---|
| 仓库 | `Qwen/Qwen2.5-1.5B-Instruct` |
| 版本（commit） | `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` |
| 权重文件 | `model.safetensors`，3,087,467,144 字节（约 2.9 GB） |
| 精度 | 原始 bfloat16 存储 |
| 许可 | Apache-2.0 |

### 2.2 下载

推荐用 ModelScope（国内稳定）：

```powershell
py313\python.exe scripts\download_model.py --repo Qwen/Qwen2.5-1.5B-Instruct --rev 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 --dest models/Qwen2.5-1.5B-Instruct
```

脚本会依次尝试 ModelScope → hf-mirror → huggingface，成功即停，并生成
`models/Qwen2.5-1.5B-Instruct/download_manifest.json` 记录每个文件的来源与字节数。

### 2.3 校验

下载后确认权重大小与 3,087,467,144 字节一致：

```powershell
(Get-Item models\Qwen2.5-1.5B-Instruct\model.safetensors).Length
```

需要完整 sha256 时：

```powershell
Get-FileHash models\Qwen2.5-1.5B-Instruct\model.safetensors -Algorithm SHA256
```

---

## 3. 数据准备

### 3.1 数据来源

C-Eval 官方仓库 `ceval/ceval-exam`（HuggingFace Datasets）。

注意：官方 README 里的 `ceval-exam.zip` 直链已经 404，现在仓库用 parquet 组织：

```
<subject>/dev-00000-of-00001.parquet
<subject>/val-00000-of-00001.parquet
<subject>/test-00000-of-00001.parquet
```

### 3.2 下载

```powershell
py313\python.exe scripts\download_ceval.py --endpoint https://hf-mirror.com
```

只做本课题的话，8 个学科共 24 个文件就够（约 7 MB）。脚本结束后生成
`data/raw/ceval/manifest.json`，记录每个文件的 sha256。

### 3.3 生成固定子集

```powershell
py313\python.exe scripts\build_subset.py
```

产物：`data/subset/subset_v1.jsonl`，200 题，8 学科 × 25 题。

- 抽样种子：**20250601**
- 规则：每学科独立 `random.Random(seed*1000 + 学科序号)` 打乱题池后取前 25 题
- 题池：`val + dev + test` 三部分合并，但**排除少样本示例池**（见 3.4）
- 子集 sha256：`410565c715f0de7b5d73c3240ff36b0b5f16df842eba0504893140de39df387c`

子集一旦生成即冻结。`run_eval.py` 启动时会比对哈希，不一致直接拒绝运行。

### 3.4 少样本示例

少样本实验的示例取自各学科 `dev` split 的**前 3 条**，这批题目已从评测题池中**完全排除**，
避免出现"评测题就是示例"的泄漏。

示例的完整内容留证在 `data/subset/fewshot_examples.jsonl`（含来源、id、题干、选项、答案）。

可用以下命令自检无泄漏：

```powershell
py313\python.exe -c "import json; s=[json.loads(l) for l in open('data/subset/subset_v1.jsonl',encoding='utf-8')]; e=[json.loads(l) for l in open('data/subset/fewshot_examples.jsonl',encoding='utf-8')]; pool={(x['subject'],x['id']) for x in e}; print('泄漏:', sum(1 for x in s if (x['subject'],x['orig_id']) in pool))"
```

输出应为 `泄漏: 0`。

### 3.5 子集清单

200 题的完整清单见 `data/subset/subset_v1.jsonl`（每行一道题，含 qid、学科、split、题干、选项、答案）。
摘要统计见 `reports/SUMMARY.md` 与 `scripts/check_subset.py` 的输出：

```
n = 200
每学科 25 题（8 学科）
STEM 100 / Social Science 50 / Humanities 50
答案分布 A:40 B:63 C:54 D:43
```

---

## 4. 硬件与软件要求

### 4.1 硬件

| 项 | 实测环境 |
|---|---|
| CPU | 16 逻辑核（实际使用 8 线程） |
| 内存 | 运行模型约需 6.2 GB（float32） |
| GPU | RTX 3050 Laptop 4GB 存在但**未使用**（原因见 4.4） |
| 磁盘 | 模型 2.9 GB + 数据 7 MB + 环境约 1 GB |

纯 CPU 可完整跑通，无需 GPU。

### 4.2 软件版本

实际运行的版本（完整列表见 `requirements.txt`）：

| 组件 | 版本 |
|---|---|
| Python | 3.13.7 |
| PyTorch | 2.15.0+cpu |
| Transformers | 4.57.6 |
| tokenizers | 0.23.0rc0 |
| safetensors | 0.8.0 |
| numpy | 2.5.5 |
| pyarrow | 26.0.1 |

### 4.3 环境搭建

本机 Python 3.14 缺少若干包的 Windows 轮子，所以用了免安装的 Python 3.13：

1. 下载 `python-3.13.7-embed-amd64.zip`（python.org 或 huaweicloud 镜像），解压到 `py313/`
2. 打开 `py313/python313._pth`，把 `#import site` 改成 `import site`
3. 装依赖：

```powershell
py313\python.exe scripts\install_wheels.py --site-packages py313\Lib\site-packages --wheelhouse .wheel313 --packages numpy pyarrow tqdm tabulate jinja2 markupsafe safetensors tokenizers
py313\python.exe scripts\resolve_install.py --site-packages py313\Lib\site-packages --wheelhouse .wheel313 --roots torch transformers accelerate httpx
```

这两个脚本会从阿里云 PyPI 镜像下载 wheel 并解压到 site-packages，绕开了 pip 在本机
无法写临时目录的问题。

如果所在机器网络正常、Python 版本合适，直接用标准 pip 即可：

```powershell
pip install -r requirements.txt
```

### 4.4 为什么用 CPU

本机显卡驱动版本 471.96，只支持 CUDA ≤ 11.4；而可用的 PyTorch CUDA 轮子（cp313/cp314）
都要求 CUDA ≥ 12.6（驱动 ≥ 525）。实测 `torch 2.10.0+cu126` 会报：

```
CUDA initialization: The NVIDIA driver on your system is too old (found version 11040)
```

更新驱动需要管理员权限和重启，本次未做。改用 CPU 后环境完全可复现。

若要在 GPU 上跑，改动 `configs/*.json` 里的三个字段即可：

```json
"device": "cuda", "dtype": "float16", "batch_size": 2
```

显存 4GB 比较紧张，必要时把 `batch_size` 降到 1。

---

## 5. 基线命令

### 5.1 先做检查

```powershell
# 配置合法性自检（防止"改动写了但没生效"）
py313\python.exe scripts\check_configs.py

# 评分规则单元测试，应为 "26 parser cases, fails=0"
py313\python.exe tests\test_parser.py
```

### 5.2 跑基线

```powershell
# 先用 5 题试跑，确认耗时
py313\python.exe scripts\run_eval.py --config configs\exp_p0_baseline.json --limit 5

# 完整 200 题（约 17 分钟）
py313\python.exe scripts\run_eval.py --config configs\exp_p0_baseline.json
```

产物：

```
results/runs/P0_baseline/
├── items.jsonl     每题的完整提示、原始输出、抽取结果、评分、耗时
└── summary.json    汇总指标、配置、代码指纹、git commit
```

---

## 6. 改进命令

四项改进，每个都有对应的基线对照。按建议顺序执行：

```powershell
# A 组：提示词
py313\python.exe scripts\run_eval.py --config configs\exp_pA1_strict_format.json   # 约 17 分钟
py313\python.exe scripts\run_eval.py --config configs\exp_pA3_role.json            # 约 17 分钟

# B 组：少样本
py313\python.exe scripts\run_eval.py --config configs\exp_pB1_fewshot1.json        # 约 19 分钟
py313\python.exe scripts\run_eval.py --config configs\exp_pB2_fewshot3.json        # 约 26 分钟

# C 组：自检（两轮调用）
py313\python.exe scripts\run_eval.py --config configs\exp_pC1_selfcheck.json       # 约 34 分钟

# D 组：采样与投票
py313\python.exe scripts\run_eval.py --config configs\exp_pD0_single_t07.json      # 约 16 分钟（同预算对照）
py313\python.exe scripts\run_eval.py --config configs\exp_pD1_sc5_t07.json         # 约 6 小时

# 小组最终方案与消融
py313\python.exe scripts\run_eval.py --config configs\exp_final_B1_sc2.json        # 约 45 分钟（消融）
py313\python.exe scripts\run_eval.py --config configs\exp_final_B1_sc3.json        # 约 2 小时（最终方案）

# 多 seed 确定性验证（前 60 题，共约 50 分钟）
foreach ($s in 1..5) {
  py313\python.exe scripts\run_eval.py --config "configs\exp_p0_seed$s.json"
  py313\python.exe scripts\run_eval.py --config "configs\exp_pB1_seed$s.json"
}
```

一次性全部跑完可以用 `scripts/run_all.py`。

### 每个实验改了什么

| 配置 | 改动 | 与基线的唯一差异 |
|---|---|---|
| `exp_p0_baseline` | 基线 | — |
| `exp_pA1_strict_format` | 提示词末尾加强制格式要求 | `prompt` 字段 |
| `exp_pA3_role` | 提示词开头加学科专家角色 | `prompt` 字段 |
| `exp_pB1_fewshot1` | 加 1 个 dev 示例 | `n_shots: 1` |
| `exp_pB2_fewshot3` | 加 3 个 dev 示例 | `n_shots: 3` |
| `exp_pC1_selfcheck` | 第二轮自检调用 | `mode: selfcheck` |
| `exp_pD0_single_t07` | 只开采样不投票（对照） | 解码参数 |
| `exp_pD1_sc5_t07` | 采样 5 次多数投票 | `mode: selfconsistency, n_samples: 5` |
| `exp_final_B1_sc2` | 0-shot + 2 次投票（消融） | — |
| `exp_final_B1_sc3` | 1-shot + 3 次投票（最终方案） | — |

其余设置（模型、子集、max_new_tokens、batch、seed）全部保持一致。

---

## 7. 评分命令

评分规则写在 `src/parser.py`，冻结于任何正式实验之前。

### 7.1 规则说明

模型生成文本后，按以下顺序抽取唯一最终选项：

| 优先级 | 规则 | 触发条件 |
|---|---|---|
| R0 | 首行单独字母 | 输出第一行（去空白/粗体后）恰是一个选项字母，其后另起一行开始解释 |
| R1 | 答案标记行 | 最后一个形如 `答案：X` / `答案: X` / `答案是X` 的行 |
| R2 | 整段单个字母 | 去掉空白后整段输出就是一个字母 |
| R3 | 结论句 | 输出末尾 80 字内出现「所以/因此/答案是/应选/我选 + 字母」 |
| R4 | 无法确定 | 记为格式无效，**计为错误** |

推理过程中提到的选项字母不算答案，只有上述规则命中的才算。

### 7.2 单元测试

```powershell
py313\python.exe tests\test_parser.py
```

26 个用例覆盖了各条规则及其边界，包括历史 bug 的回归用例。

### 7.3 重新评分或汇总

```powershell
# 汇总成表
py313\python.exe scripts\make_tables.py

# 生成实验记录表（含 commit hash、解码参数、健康检查）
py313\python.exe scripts\make_log.py

# 改对/改错 + McNemar 检验
py313\python.exe scripts\compare.py

# 错误案例分类
py313\python.exe scripts\analyze_errors.py --base P0_baseline --against P_A1_strict_format P_A3_role P_B1_fewshot1 P_B2_fewshot3 P_C1_selfcheck P_D0_single_t07 P_D1_sc5_t07 FINAL_B1_sc3 ABL_sc2_noshot_equiv

# 多 seed 确定性验证
py313\python.exe scripts\variance.py
```

---

## 8. 目录结构

```
ceval-slms/
├── README.md                     本文件
├── CODE.md                       全部 Python 源码（21 个文件，2468 行）
├── SOURCES.md                    模型/数据/代码来源与修改说明
├── DATA_AND_CONFIG.md            子集清单、提示模板、生成配置
├── requirements.txt              依赖版本锁
├── PLAN.md                       阶段进度与分工
├── configs/                      20 个实验配置
│   └── subset_v1.json            子集协议快照（含哈希）
├── src/
│   ├── parser.py                 评分规则（冻结）
│   ├── prompts.py                提示词模板
│   ├── runner.py                 模型加载与生成
│   └── health.py                 运行期检查
├── scripts/                      下载、构建、运行、汇总共 15 个脚本
├── tests/test_parser.py          26 条评分规则单测
├── data/
│   ├── raw/ceval/                C-Eval 原始 parquet + manifest.json
│   └── subset/
│       ├── subset_v1.jsonl       200 题评测子集
│       └── fewshot_examples.jsonl 少样本示例留证
├── results/runs/                 每个实验的 items.jsonl + summary.json
└── reports/                      8 份分析报告
```

---

## 9. 结果与结论

| 实验 | 准确率 | 变化 | 格式有效率 | 单题耗时 | 相对耗时 |
|---|---|---|---|---|---|
| 基线 | 53.00% | — | 87.50% | 5.08 s | 1.00x |
| A1 严格格式 | 52.50% | −0.50 | 100.00% | 5.17 s | 1.02x |
| A3 角色设定 | 54.50% | +1.50 | 99.00% | 5.21 s | 1.02x |
| B1 1-shot | **57.50%** | **+4.50** | 98.50% | 5.80 s | 1.14x |
| B2 3-shot | 58.00% | +5.00 | 98.50% | 7.78 s | 1.53x |
| C1 自检 | 44.00% | **−9.00** | 76.00% | 10.15 s | 2.00x |
| D0 单采样对照 | 47.50% | −5.50 | 84.00% | 4.77 s | 0.94x |
| D1 5 次投票 | 57.00% | +4.00 | 99.50% | 60.3 s | 11.87x |
| 消融 2 投票 | 51.00% | −2.00 | 94.50% | 13.4 s | 2.63x |
| 最终方案 | 58.00% | +5.00 | 99.50% | 35.4 s | 6.96x |

三条主要结论：

1. **唯一统计显著的改进是负效果。** C1 自检 −9.00pp，McNemar p=0.010；其余所有正效果 p 值在 0.11~0.22，只能算趋势。
2. **格式修好不等于答对。** A1 把格式有效率拉到 100%（25 道无效题全部可解析），但准确率反降 0.5pp，改对 20 题、改错 21 题。
3. **采样本身有害。** 单次采样比贪心低 5.5pp；投票要到 5 次才有效，收益仍不如直接给一个示例。

详细分析见 `reports/analysis.md`，完整数据见 `reports/SUMMARY.md` 与 `reports/comparison.md`。

---

## 10. 已知问题

**截断**：基线 200 题全部触达 `max_new_tokens=16` 上限，因为模型习惯「先答后解释」。
这会影响 CoT 类实验，也是数学科格式有效率偏低（52%）的直接原因。
后续应把 `max_new_tokens` 提到 64 以上再测。

**样本量**：200 题单题值 0.5pp，95% 置信区间半宽约 ±6.9pp，正效果难以达到统计显著。

**协议差异**：全程只用生成式作答，未使用 C-Eval 官方的选项概率打分，绝对分数不可与官方榜单比较。

**未做污染检测**：C-Eval 是公开基准，不据此声称模型的真实泛化能力。
