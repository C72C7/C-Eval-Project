# 模型、数据与代码来源说明

本文件说明本课题使用的模型、数据、评测代码分别从哪来，以及小组自己改动/编写了哪些部分。

---

## 1. 数据：C-Eval

### 1.1 来源

| 项 | 内容 |
|---|---|
| 名称 | C-Eval：A Multi-Level Multi-Discipline Chinese Evaluation Suite for Foundation Models |
| 论文 | Huang et al., NeurIPS 2023，<https://arxiv.org/abs/2305.08322> |
| 数据地址 | HuggingFace `ceval/ceval-exam`，<https://huggingface.co/datasets/ceval/ceval-exam> |
| 官方项目 | <https://github.com/hkust-nlp/ceval>（原仓库为 SJTU-LIT/ceval） |
| 规模 | 13948 道中文四选一题，覆盖 52 个学科、4 个难度层次 |
| 许可 | **CC BY-NC-SA 4.0**（仅限非商业用途） |

### 1.2 获取方式的调整

C-Eval 官方 README 提供的下载方式是：

```
wget https://huggingface.co/datasets/ceval/ceval-exam/resolve/main/ceval-exam.zip
```

实测该链接已返回 **404**，仓库现在改用 parquet 组织，每个学科三个文件：

```
<subject>/dev-00000-of-00001.parquet
<subject>/val-00000-of-00001.parquet
<subject>/test-00000-of-00001.parquet
```

因此我们编写了 `scripts/download_ceval.py`，按上述路径直接下载，并记录每个文件的 sha256。
这是**对获取方式的适配，数据集内容本身未做任何修改**。

### 1.3 小组对数据做了什么

只做了一件事：**抽样**。

- 从 52 个学科中选了 8 个
- 每个学科按固定种子抽取 25 题，共 200 题
- 抽样脚本 `scripts/build_subset.py`，种子 20250601

**没有做的事**：

- 没有修改任何题目内容、选项或参考答案
- 没有根据模型答题结果筛选或剔除题目
- 没有删除答错或格式不合要求的题

抽样时特意排除了各学科 `dev` 的前 3 条，因为这 3 条要用作少样本示例，
排掉它们可以避免"评测题恰好就是示例"的泄漏。

---

## 2. 模型：Qwen2.5-1.5B-Instruct

### 2.1 来源

| 项 | 内容 |
|---|---|
| 名称 | Qwen2.5-1.5B-Instruct |
| 发布方 | 阿里云通义千问团队 |
| 仓库 | <https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct> |
| 同一模型（国内） | <https://www.modelscope.cn/models/Qwen/Qwen2.5-1.5B-Instruct> |
| 版本 | commit `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` |
| 权重文件 | `model.safetensors`，3,087,467,144 字节 |
| sha256 | `DD924A11B4C220F385B51FFA522DAEA7C9F3D850E31B162BB5661DF483C6D3EE` |
| 原始精度 | bfloat16 |
| 许可 | Apache-2.0 |

### 2.2 选择理由

课题要求选 0.5B–3B 级别的指令模型。三个候选的对比：

| 候选 | 能否在本机跑 | 优点 | 缺点 |
|---|---|---|---|
| Qwen2.5-0.5B | 很轻松 | 快、省内存 | 中文能力弱，格式失败率高，会掩盖提示词类改进的效果 |
| **Qwen2.5-1.5B** | **可以（float32 CPU）** | 无需量化、指令模板清晰、中文能力够用 | CPU 上较慢，单题约 5 秒 |
| Qwen2.5-3B | 需 4bit 量化 | 能力更强 | 量化本身引入额外变量，会让受控对照不干净 |

选 1.5B 的核心理由是**可以完整加载原始精度**，不需要量化。
量化虽然省显存，但会引入量化误差这个隐藏变量，使"只改一个因素"难以保证。

### 2.3 小组对模型做了什么

**没有做任何微调或修改**。使用官方发布的原始权重文件。

这一点和课题的要求一致：作业常见问题里明确说明不需要训练或微调。

---

## 3. 评测代码

### 3.1 本组自研部分

以下所有代码都是本组自己写的，未使用任何第三方评测框架：

| 文件 | 作用 |
|---|---|
| `src/parser.py` | 答案抽取与评分规则 |
| `src/prompts.py` | 提示词模板 |
| `src/runner.py` | 模型加载、批量生成、计时 |
| `src/health.py` | 运行期健康检查与跑后自检 |
| `scripts/download_ceval.py` | 下载 C-Eval parquet |
| `scripts/build_subset.py` | 固定种子抽样 + 防泄漏 |
| `scripts/download_model.py` | 多源下载模型 |
| `scripts/run_eval.py` | 实验执行入口 |
| `scripts/run_all.py` | 批量执行全部实验 |
| `scripts/check_configs.py` | 配置合法性自检 |
| `scripts/check_subset.py` | 子集健康检查 |
| `scripts/make_tables.py` | 汇总结果表 |
| `scripts/make_log.py` | 生成实验记录表 |
| `scripts/compare.py` | 改对/改错 + McNemar 检验 |
| `scripts/analyze_errors.py` | 错误案例分类 |
| `scripts/variance.py` | 多 seed 确定性分析 |
| `scripts/install_wheels.py` / `resolve_install.py` | 环境搭建辅助 |
| `tests/test_parser.py` | 评分规则单元测试（26 条） |

### 3.2 参考了官方模板的部分

`src/prompts.py` 里的**基线模板**（`p0_baseline`）改写自 C-Eval 官方 README 给出的
answer-only prompt：

官方原文：

```
以下是中国关于{科目}考试的单项选择题，请选出其中的正确答案。

{题目1}
A. {选项A}
B. {选项B}
C. {选项C}
D. {选项D}
答案：A
```

我们的改动：

- 去掉示例部分（因为我们做 zero-shot 基线）
- 把 `{科目}` 替换成中文科目名（如"高中数学"），
  官方模板里的 `{科目}` 同时也是中文名，这里保持一致

其余变体（A1 严格格式、A3 角色设定、C1 自检）都是本组自行设计的。

### 3.3 未使用的部分

课题提到了 lm-evaluation-harness 可以接入 C-Eval，但本组**没有使用**。
原因是它只做选项概率打分，而我们要求的是生成式作答并手工解析最终选项。
自己实现可以让评分规则完全透明、可单元测试。

### 3.4 依赖库

| 组件 | 版本 | 用途 |
|---|---|---|
| PyTorch | 2.15.0+cpu | 张量计算与模型推理 |
| Transformers | 4.57.6 | 模型加载、生成 |
| tokenizers | 0.23.0rc0 | 分词 |
| safetensors | 0.8.0 | 权重读取 |
| numpy / pyarrow | 2.5.5 / 26.0.1 | 数值计算与 parquet 读取 |

完整版本锁见 `requirements.txt`。

---

## 4. 学术规范说明

### 4.1 数据污染

C-Eval 是公开基准，无法排除模型预训练阶段接触过这些题目的可能。
本课题**未做污染检测**，因此不据此宣称模型的真实泛化能力。
报告中所有结论只针对本组抽取的 200 题子集，不表述为完整 C-Eval 成绩。

### 4.2 协议差异

C-Eval 官方榜单对部分模型使用"选项概率打分"（计算 A/B/C/D 四个 token 的生成概率取最大）。
本组全程使用**生成式作答**：让模型自由生成，再按固定规则解析最终选项。

两种方式的分数不可直接比较。报告中所有对照都是组内横向比较。

### 4.3 基线来源

所有基线与改进的分数**均来自本组在本机的实际运行**，
可在 `results/runs/<实验编号>/items.jsonl` 中逐题查阅。
未引用任何论文或模型卡上的数字作为基线。

### 4.4 关于 AI 编程辅助

本项目在编写和调试过程中使用了 AI 编程辅助工具，用途包括：代码编写、环境排错、文档整理。

所有关键逻辑都经过实测验证：

- 评分规则有 26 条单元测试，全部通过
- 抽样过程不使用任何模型输出
- 每次实验的原始输出与评分记录完整保留，可逐题复核
- 实验执行有三道自动检查（跑前配置校验、跑中健康检查、跑后自洽校验）

组员应能独立解释 `src/` 下的每个模块、`parser.py` 的评分规则，以及每项实验的设计与控制变量。

---

## 5. 声明汇总

| 内容 | 来源 | 小组修改 |
|---|---|---|
| C-Eval 题目 | ceval/ceval-exam，CC BY-NC-SA 4.0 | 仅抽样，未改内容 |
| Qwen2.5-1.5B-Instruct | 阿里云通义千问，Apache-2.0 | 未修改，未微调 |
| 基线提示模板 | C-Eval 官方 README | 去掉示例、科目名中文化 |
| 其余提示模板 | — | 本组自研 |
| 评分规则 | — | 本组自研 |
| 全部评测与实验代码 | — | 本组自研 |
