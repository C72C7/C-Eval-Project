"""生成 C-Eval 本组自选子集。使用项目 decode 环境运行。"""
import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

VERSION = "617524a00b307ff6f9933702f724131fe12ca7ce"
SEED = 20261201
SUBJECTS = {
    "college_programming": "大学编程", "college_chemistry": "大学化学",
    "middle_school_biology": "初中生物", "middle_school_history": "初中历史",
    "chinese_language_and_literature": "中国语言文学", "logic": "逻辑学",
    "college_economics": "大学经济学", "education_science": "教育学",
    "law": "法学", "accountant": "注册会计师",
}
OUT = Path(__file__).resolve().parent / "data" / "正式考卷200题"


def fetch(subject):
    response = requests.get("https://datasets-server.huggingface.co/rows", params={
        "dataset": "ceval/ceval-exam", "config": subject, "split": "val",
        "offset": 0, "length": 100,
    }, timeout=60)
    response.raise_for_status()
    if response.headers.get("X-Revision") != VERSION:
        raise ValueError("官方在线数据版本已变化，请保留原考卷并核对版本。")
    data = response.json()
    rows = [entry["row"] for entry in data["rows"]]
    assert 20 <= len(rows) == data["num_rows_total"]
    assert len({r["id"] for r in rows}) == len(rows)
    for row in rows:
        assert row["answer"] in list("ABCD")
        assert all(row[k].strip() for k in ["question", "A", "B", "C", "D"])
    def rank(row):
        key = f"{SEED}|{subject}|{row['id']}"
        return hashlib.sha256(key.encode()).digest()
    return len(rows), sorted(sorted(rows, key=rank)[:20], key=lambda r: r["id"])


def csv_bytes(rows):
    import io
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8-sig")


def main():
    questions, answers, counts = [], [], {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for subject, (count, selection) in zip(SUBJECTS, pool.map(fetch, SUBJECTS)):
            counts[subject] = count
            for row in selection:
                key = dict(卷内序号=len(questions)+1, 学科=SUBJECTS[subject],
                           subject=subject, split="val", id=row["id"])
                questions.append(dict(key, **{k: row[k] for k in ("question", "A", "B", "C", "D")}))
                answers.append(dict(key, answer=row["answer"]))
    assert len(questions) == 200 and len({q["question"].strip() for q in questions}) == 200
    files = {"正式考卷.csv": csv_bytes(questions), "标准答案.csv": csv_bytes(answers)}
    meta = {
        "名称": "C-Eval 本组自选子集", "来源": "https://huggingface.co/datasets/ceval/ceval-exam",
        "版本": VERSION, "划分": "val", "总题数": 200, "每科题数": 20,
        "选科理由": "兼顾理工、人文、社会科学和职业知识；各科等量，且避开六题试跑的两个学科。",
        "种子": SEED, "规则": "每科按 SHA-256(种子|subject|id) 的摘要升序取前20题，再按原始 id 排序。排序仅使用标识。",
        "学科": SUBJECTS, "各科原始题数": counts,
        "SHA256": {n: hashlib.sha256(b).hexdigest() for n,b in files.items()},
    }
    files["抽题记录.json"] = json.dumps(meta, ensure_ascii=False, indent=2).encode("utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        path = OUT / name
        if path.exists() and path.read_bytes() != content:
            raise FileExistsError(f"已有不同内容，保留原件：{path}")
    for name, content in files.items():
        path = OUT / name
        if not path.exists():
            path.write_bytes(content)
    print(OUT, len(questions), counts)


if __name__ == "__main__":
    main()

