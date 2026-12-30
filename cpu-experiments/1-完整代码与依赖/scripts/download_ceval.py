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
