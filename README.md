# 第一组 C-Eval 小语言模型评测
最终方案为改进七 LoRA。结论和五道逐题案例见《结果报告》，成员分工和复现见《成员贡献与复现》，逐次运行见《实验总表》及 results。
## 环境与模型
正式 GPU 实验使用 Windows、Python 3.8.10、RTX 3050 Laptop GPU、BF16、PyTorch 2.0.0+cu118、Transformers 4.45.2。先在独立环境执行：
```powershell
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu118
python -m notebook
```
Qwen/Qwen2.5-1.5B-Instruct 正式权重 revision 为 989aa7980e4cf806f80c7fef2b1adb7bc71aa306。使用 Hugging Face Hub 的 snapshot_download，传入该 revision，将文件下载到 models/Qwen2.5-1.5B-Instruct。按模型文件SHA256.txt 核对文件。本包保留1.5B正式实验入口。
## 数据与运行
C-Eval 来源为 ceval/ceval-exam。正式卷采用 val 的 10 个学科，每科 20 道，哈希抽样种子为 20261201。各卷的学科、版本和抽样规则见 data 下的抽题记录。复现使用已锁定的 CSV。从头抽样时参考 build_exam.py 和 build_reserve_exam.py，先检查脚本所需原始数据；复跑用固定试卷。
在仓库根目录启动 Jupyter。正式卷基线可运行 Qwen15B_1.ipynb 的 ABCD 配置，或读取 Qwen15B_4.ipynb 的正式卷基线对照。运行 Qwen15B_4.ipynb 比较基线与 LoRA，Qwen15B_4_reserve.ipynb 验证原适配器迁移，Qwen15B_4_reserve_matched.ipynb 验证备用卷同科训练。按顺序运行单元格。Notebook 保留提示词、生成与评分代码，逐题结果及汇总输出到 results 下的独立运行目录。
评分按预定规则提取最终答案 A/B/C/D。无唯一有效选项按错误计，分母仍为全卷。准确率、格式有效率、耗时和逐题输出分别记录。正式卷、备用卷与队友 CPU 子集使用各自基线。
 
## 精简包范围
正式提交的四类 GPU 改进共用固定正式卷和 ABCD 基线。在结果表、答辩稿中提及的 CPU 实验属于历史补充对照，原始文件可从完整归档查阅。备用卷迁移可加载随包提供的正式卷 LoRA 适配器。模型基础权重需按上文另行获取。

## 陈阳交叉复跑脚本（可独立运行）

另附独立脚本 `reproduce_lora_chenyang.py`，按 Qwen15B_4.ipynb 同配置复跑改进七 LoRA。脚本以自身所在目录为根（`ROOT = Path(__file__).resolve().parent`），与 `data/`、`results/`、`run_eval.py` 同处提交包根目录，无需改动路径即可运行。



本机复跑环境：Windows、Python 3.13.14、PyTorch 2.6.0+cu124、Transformers 4.45.2、huggingface_hub 0.36.2、NVIDIA GTX 1660 Ti（Turing，6GB）。该卡原生不支持 BF16，故脚本强制 `dtype = torch.float16`；若设备原生支持 BF16，可将该行改回 `torch.bfloat16` 与原方案采用相同精度。其余训练与评测配置（种子 42、秩 4、alpha 8、lr 1e-4、20 题 3 轮、贪心、最大生成长度 48）与原 Notebook 一致。



运行步骤（在提交包根目录执行，需 CUDA GPU 与约 3.1GB 可用磁盘）：

```powershell

python -m pip install "torch==2.6.0+cu124" --index-url https://download.pytorch.org/whl/cu124

python -m pip install transformers==4.45.2 huggingface_hub

python reproduce_lora_chenyang.py

```

脚本自动下载指定 revision 的模型权重并按 `模型文件SHA256.txt` 校验、核对固定考卷与卷外 20 题，再训练并评测 200 题，结果写入 `results/1.5B_LoRA20题/<运行编号>/`。本机运行编号 20261204_001700_931876，答对 125/200，逐题日志及汇总在该目录下。



版本凭证：

- 复跑脚本 SHA256：`8ed037cdd7a48e8ae464a172ab4c8ec47069c77c12b72783764bf80fec1a4205`

- 评分器 `run_eval.py` SHA256：`fd7f8634ce6883f6542a4ac4b7a09bd72c9cd5fcad2e117a5e2e43af4d956609`

- 本机复跑代码版本 commit：`e8ff98f84a0c7a457e0486bdcb92ebf97fb4740c`（2026-12-04 01:17 +0800，锁定脚本、数据、逐题产物与提交材料）

- 文档补记 commit：`aa04ec73455c07dac18ffc0ad20239ec2fe2c2d5`（回填上述 hash 与运行说明；hash 不能自指，故分两次提交）



原组 GPU 实验无历史 Git 提交，以各 Notebook / 脚本指纹锁定版本；上述 commit 仅标识本次本机复跑所依据的代码版本，是本机新建的本地提交，不是原组历史提交。

## 提交文件索引

以本包根目录《结果报告》《成员贡献与复现》《实验总表》为准。原答辩 PPT 保留历史汇报内容。CPU 源码和配置见 cpu-experiments；12 月 5 日配置及源码版本凭证见张芮恺补充材料；交叉复跑和逐题结果均可从总表定位。


## 模型准备命令

在包根目录使用上述基础环境执行：

```powershell
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='Qwen/Qwen2.5-1.5B-Instruct', revision='989aa7980e4cf806f80c7fef2b1adb7bc71aa306', local_dir='models/Qwen2.5-1.5B-Instruct')"
```
