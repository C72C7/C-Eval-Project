# 数据子集与生成配置清单

本文件列出交付要求中的"数据子集清单、抽样脚本与种子、模型版本/文件校验值、完整提示模板和生成配置"。

---

## 1. 数据子集清单

### 1.1 子集规格

| 项 | 值 |
|---|---|
| 文件 | `data/subset/subset_v1.jsonl`（每行一道题） |
| 题数 | 200 |
| 学科数 | 8，每学科 25 题 |
| 大类分布 | STEM 100 / Social Science 50 / Humanities 50 |
| 答案分布 | A:40 B:63 C:54 D:43 |
| 题干长度 | 最短 9 字，中位 34 字，最长 178 字 |
| **sha256** | `410565c715f0de7b5d73c3240ff36b0b5f16df842eba0504893140de39df387c` |

### 1.2 学科明细

| 学科（英文） | 中文名 | 大类 | 题数 |
|---|---|---|---|
| high_school_mathematics | 高中数学 | STEM | 25 |
| college_physics | 大学物理 | STEM | 25 |
| computer_network | 计算机网络 | STEM | 25 |
| high_school_chemistry | 高中化学 | STEM | 25 |
| high_school_geography | 高中地理 | Social Science | 25 |
| college_economics | 大学经济学 | Social Science | 25 |
| high_school_history | 高中历史 | Humanities | 25 |
| chinese_language_and_literature | 中国语言文学 | Humanities | 25 |

选取理由：覆盖四个大类中的三类（STEM / 社科 / 人文），既有中学水平也有大学水平，
题目类型涵盖记忆、理解与计算，能反映小模型的能力层次差异。

### 1.3 字段说明

每行一个 JSON 对象：

```json
{
  "qid": "high_school_mathematics:val:7",
  "subject": "high_school_mathematics",
  "category": "STEM",
  "split": "val",
  "orig_id": 7,
  "question": "题干……",
  "A": "选项A内容",
  "B": "选项B内容",
  "C": "选项C内容",
  "D": "选项D内容",
  "answer": "C",
  "explanation": "官方解析（仅留档，不进入提示词）"
}
```

### 1.4 查看清单

```powershell
# 每学科题数
py313\python.exe scripts\check_subset.py

# 前 5 题
Get-Content data\subset\subset_v1.jsonl -TotalCount 5
```

---

## 2. 抽样脚本与种子

### 2.1 脚本

`scripts/build_subset.py`

### 2.2 抽样规则

1. **题池构建**：对每个学科，把 `val`、`dev`、`test` 三个 split 的题目合并（共 180~557 题不等）
2. **排除示例池**：把各学科 `dev` split 的**前 3 条**从题池中剔除。
   这 3 条会被用作少样本示例，必须避免"评测题就是示例"的泄漏。
3. **抽样**：每学科用独立的伪随机数发生器 `random.Random(seed * 1000 + 学科序号)` 打乱题池，取前 25 题
4. **学科序号**按学科名字典序排列
5. **充足性**：若总数不足 200，则按轮转从各学科剩余题中补齐（本次实际未触发）

### 2.3 种子

```
seed = 20250601
每学科实际种子 = 20250601 * 1000 + 学科序号
```

例：高中数学学科序号为 3，则 `random.Random(20250601003)`。

### 2.4 可复现性

同一份原始数据 + 同一脚本 + 同一种子，必然得到同一子集。
生成后 `build_subset.py` 会用**实际写盘字节**计算 sha256 写入 `configs/subset_v1.json`。

```json
{
  "version": "v1",
  "seed": 20250601,
  "split": "val",
  "pool_splits": ["val", "dev", "test"],
  "per_subject": 25,
  "min_items": 200,
  "demo_k_max": 3,
  "subset_sha256": "410565c715f0de7b5d73c3240ff36b0b5f16df842eba0504893140de39df387c",
  "n_items": 200
}
```

### 2.5 防泄漏验证

```powershell
py313\python.exe -c "import json; s=[json.loads(l) for l in open('data/subset/subset_v1.jsonl',encoding='utf-8')]; e=[json.loads(l) for l in open('data/subset/fewshot_examples.jsonl',encoding='utf-8')]; pool={(x['subject'],x['id']) for x in e}; print('泄漏:', sum(1 for x in s if (x['subject'],x['orig_id']) in pool))"
```

输出 `泄漏: 0` 表示子集中没有任何题目被用作示例。

此外 `run_eval.py` 每次启动都会校验子集哈希，不一致直接拒绝运行。

---

## 3. 模型版本与文件校验值

### 3.1 模型

| 项 | 值 |
|---|---|
| 仓库 | `Qwen/Qwen2.5-1.5B-Instruct` |
| commit | `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` |
| 权重文件 | `model.safetensors` |
| 字节数 | **3,087,467,144** |
| sha256 | `DD924A11B4C220F385B51FFA522DAEA7C9F3D850E31B162BB5661DF483C6D3EE` |
| 原始精度 | bfloat16 |
| 许可 | Apache-2.0 |

### 3.2 数据文件

| 文件 | 字节数 | sha256 |
|---|---|---|
| `data/subset/subset_v1.jsonl` | 86,205 | `410565c715f0de7b5d73c3240ff36b0b5f16df842eba0504893140de39df387c` |
| `data/subset/fewshot_examples.jsonl` | 13,038 | `F79D91E05EFDAD92AC53A314CB75AF7B949DE03F89884BDA034C7ECD798BBC63` |

原始 C-Eval parquet 文件（24 个）的 sha256 记录在 `data/raw/ceval/manifest.json`。

### 3.3 校验命令

```powershell
# 权重
Get-FileHash models\Qwen2.5-1.5B-Instruct\model.safetensors -Algorithm SHA256

# 子集
Get-FileHash data\subset\subset_v1.jsonl -Algorithm SHA256
```

---

## 4. 完整提示模板

以下模板由 `src/prompts.py` 生成，`{题目}`、`{选项}` 等在运行时替换。

### 4.1 基线 P0（`p0_baseline`）

```
以下是中国关于{科目中文名}考试的单项选择题，请选出其中的正确答案。

{题干}
A. {选项A}
B. {选项B}
C. {选项C}
D. {选项D}
答案：
```

示例（高中数学）：

```
以下是中国关于高中数学考试的单项选择题，请选出其中的正确答案。

函数 f(x)=x^2-2x 的对称轴是____
A. x=-1
B. x=0
C. x=1
D. x=2
答案：
```

### 4.2 A1 严格格式（`pA1_strict_format`）

```
以下是中国关于{科目中文名}考试的单项选择题，请选出其中的正确答案。

{题干}
A. {选项A}
B. {选项B}
C. {选项C}
D. {选项D}
请严格按照如下格式作答，不要输出任何解释性文字：
答案：X
（其中 X 必须是 A、B、C、D 中的一个）
答案：
```

### 4.3 A3 角色设定（`pA3_role_expert`）

```
你是一位资深的中文{科目中文名}学科专家，擅长准确解答单项选择题。
以下是中国关于{科目中文名}考试的单项选择题，请选出其中的正确答案。

{题干}
A. {选项A}
B. {选项B}
C. {选项C}
D. {选项D}
请在最后一行给出你的选择，格式为"答案：X"。
答案：
```

### 4.4 B 组少样本（基线模板 + 前置示例）

1-shot：

```
以下是中国关于{科目中文名}考试的单项选择题，请选出其中的正确答案。

{示例题干}
A. {示例选项A}
B. {示例选项B}
C. {示例选项C}
D. {示例选项D}
答案：{示例答案}

{题干}
A. {选项A}
B. {选项B}
C. {选项C}
D. {选项D}
答案：
```

3-shot 即在示例区连续放 3 个 `示例题干 + 选项 + 答案` 块。

示例取自各学科 `dev` 前 3 条，内容已在 `data/subset/fewshot_examples.jsonl` 留证。

### 4.5 C1 自检第二轮（`c1_reexamine`）

```
以下是中国关于{科目中文名}考试的单项选择题。

{题干}
A. {选项A}
B. {选项B}
C. {选项C}
D. {选项D}

之前的回答如下：
{第一轮完整输出}

请仔细检查上述回答是否有误。如果发现错误请给出正确选项；如果没有错误请坚持原选项。
最后一行必须严格写成"答案：X"，X 为 A、B、C、D 之一。
答案：
```

### 4.6 D 组投票

提示词与基线完全相同。区别只在解码（`do_sample=true, temperature=0.7, top_p=0.9`）
和聚合（对同一题的 N 次采样结果取多数票，平票取字母序最小）。

---

## 5. 生成配置

### 5.1 通用参数

| 参数 | 值 | 说明 |
|---|---|---|
| `max_new_tokens` | 16 | 所有单轮实验一致 |
| `do_sample` | false | 贪心解码（除 D 组） |
| `batch_size` | 8 | 左填充 |
| `seed` | 0 | PyTorch 随机种子 |
| `device` | cpu | — |
| `dtype` | float32 | — |

### 5.2 逐实验配置

| 实验 | prompt | n_shots | mode | n_samples | do_sample | T | top_p | max_new |
|---|---|---|---|---|---|---|---|---|
| P0_baseline | p0_baseline | 0 | single | 1 | false | — | — | 16 |
| P_A1_strict_format | pA1_strict_format | 0 | single | 1 | false | — | — | 16 |
| P_A3_role | pA3_role_expert | 0 | single | 1 | false | — | — | 16 |
| P_B1_fewshot1 | p0_baseline | 1 | single | 1 | false | — | — | 16 |
| P_B2_fewshot3 | p0_baseline | 3 | single | 1 | false | — | — | 16 |
| P_C1_selfcheck | p0_baseline | 0 | selfcheck | 1 | false | — | — | 16 |
| P_D0_single_t07 | p0_baseline | 0 | single | 1 | true | 0.7 | 0.9 | 16 |
| P_D1_sc5_t07 | p0_baseline | 0 | selfconsistency | 5 | true | 0.7 | 0.9 | 16 |
| FINAL_B1_sc3 | p0_baseline | 1 | selfconsistency | 3 | true | 0.7 | 0.9 | 16 |
| ABL_sc2_noshot_equiv | p0_baseline | 0 | selfconsistency | 2 | true | 0.7 | 0.9 | 16 |

完整配置（含 owner、change 字段）见 `configs/exp_*.json`。

### 5.3 评测协议

- **答对判定**：抽取出的最终选项等于参考答案
- **格式有效率**：能按规则抽出唯一选项的题数 / 总题数
- **计时口径**：仅包含 `model.generate` 调用（已 `torch.cuda.synchronize` 包裹，CPU 下无此问题），不含分词与提示构造
- **单题耗时**：批次总耗时 / 批次题数

### 5.4 重复采样规则

D 组（投票）对同一题生成 N 次，每次独立采样。
解析规则与单次实验完全相同，无效票弃权。
平票时取字母序最小者（规则固定，避免随机性）。
