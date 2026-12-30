# 交付材料索引

课题组提交材料，按作业第七节要求组织为五个文件夹。

| 序号 | 作业要求 | 对应文件夹 | 主要文件 |
|---|---|---|---|
| 1 | 完整可运行代码和依赖版本 | `1-完整代码与依赖/` | `CODE.md`（全部源码汇总）、`requirements.txt`、`src/`、`scripts/`、`tests/` |
| 2 | README：模型获取、数据准备、硬件要求、基线/改进/评分命令 | `2-README/` | `README.md` |
| 3 | 标注模型、数据、评测代码来源及小组修改部分 | `3-来源说明/` | `SOURCES.md` |
| 4 | 数据子集清单、抽样脚本与种子、模型版本/校验值、完整提示模板和生成配置 | `4-数据子集与配置/` | `DATA_AND_CONFIG.md`、`subset_v1.jsonl`、`build_subset.py`、`subset_v1.json`、`fewshot_examples.jsonl` |
| 5 | 记录关键实验对应的 commit hash | `5-Commit记录/` | `commits.md` |

---

## 各项说明

### 1-完整代码与依赖

共 21 个 Python 文件、2468 行。

- `CODE.md` 把全部源码按用途分成六部分汇总，适合直接通读
- `src/` 四个核心模块：评分规则、提示词模板、推理、运行期检查
- `scripts/` 十六个实验与工具脚本
- `tests/` 评分规则单元测试，26 条用例

依赖版本见 `requirements.txt`。该文件同时说明了两种安装方式，因为本机环境较特殊（详见 README 第 4 节）。

### 2-README

按作业要求覆盖六项：模型获取、数据准备、硬件要求、基线命令、改进命令、评分命令。

额外包含了环境搭建步骤、目录结构、结果摘要和已知问题。

### 3-来源说明

说明 C-Eval 数据与 Qwen2.5-1.5B 模型的来源、版本、许可，以及小组做了什么改动。

特别注明了两点：
- 数据集只做了抽样，没有改题目内容
- 模型未做任何微调或修改

### 4-数据子集与配置

- `subset_v1.jsonl`：200 题评测子集，sha256 校验值记录在文档中
- `build_subset.py`：抽样脚本，种子 20250601
- `subset_v1.json`：抽样协议快照
- `fewshot_examples.jsonl`：少样本示例留证（证明未与评测集重叠）
- `DATA_AND_CONFIG.md`：完整提示模板原文、逐实验生成配置、校验值

### 5-Commit记录

每个实验的 commit hash、commit 说明、代码指纹，以及一致性说明。

---

## 运行方式

完整环境重建见 `2-README/README.md` 第 4 节。简要流程：

```powershell
# 1. 准备 Python 3.13 与依赖（按 README 第 4 节）
# 2. 下载数据与模型
py313\python.exe scripts\download_ceval.py --endpoint https://hf-mirror.com
py313\python.exe scripts\build_subset.py
py313\python.exe scripts\download_model.py

# 3. 检查评分规则
py313\python.exe tests\test_parser.py

# 4. 跑基线
py313\python.exe scripts\run_eval.py --config configs\exp_p0_baseline.json
```

注意：本材料包只含代码、配置与文档。

以下内容**未包含**，需按 `2-README/README.md` 重新生成：

| 未包含项 | 大小 | 重新生成方式 |
|---|---|---|
| 模型权重 `models/` | 2.9 GB | `download_model.py`（sha256 见第 4 项文档） |
| C-Eval 原始数据 `data/raw/` | 约 7 MB | `download_ceval.py` |
| Python 环境 `py313/` | 约 800 MB | README 第 4.3 节 |
| 实验结果 `results/runs/` | 2.2 MB | 重新跑 `run_eval.py` 生成 |

`4-数据子集与配置/configs/` 已包含全部 20 个实验配置文件，可直接用于复现。
