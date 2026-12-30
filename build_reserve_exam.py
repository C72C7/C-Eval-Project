"""生成 C-Eval 备用卷。使用项目 decode 环境运行。"""
import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

VERSION = "617524a00b307ff6f9933702f724131fe12ca7ce"
SEED = 20261202
SUBJECTS = {
    "computer_architecture": "计算机组成", "electrical_engineer": "注册电气工程师",
    "clinical_medicine": "临床医学", "plant_protection": "植物保护",
    "modern_chinese_history": "近代史纲要", "art_studies": "艺术学",
    "business_administration": "工商管理", "teacher_qualification": "教师资格",
    "legal_professional": "法律职业资格", "tax_accountant": "税务师",
}
OUT = Path(__file__).resolve().parent / "data" / "备用考卷200题"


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
    return len(rows), sorted(rows, key=rank)


def csv_bytes(rows):
    import io
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8-sig")


def main():
    import unicodedata
    def stem(row):
        return "".join(unicodedata.normalize("NFKC", row["question"]).split())
    with (OUT.parent / "正式考卷200题" / "正式考卷.csv").open(encoding="utf-8-sig", newline="") as f:
        old = list(csv.DictReader(f))
    old.extend(json.loads((OUT.parent / "试跑六题.json").read_text(encoding="utf-8-sig")))
    seen = {stem(r) for r in old}
    used = {(r["subject"], str(r["id"])) for r in old}
    questions, answers, counts = [], [], {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for subject, (count, selection) in zip(SUBJECTS, pool.map(fetch, SUBJECTS)):
            counts[subject] = count
            chosen = []
            for row in selection:
                if (subject, str(row["id"])) in used or stem(row) in seen:
                    continue
                seen.add(stem(row))
                chosen.append(row)
                if len(chosen) == 20:
                    break
            assert len(chosen) == 20
            for row in sorted(chosen, key=lambda r: r["id"]):
                key = dict(卷内序号=len(questions)+1, 学科=SUBJECTS[subject],
                           subject=subject, split="val", id=row["id"])
                questions.append(dict(key, **{k: row[k] for k in ("question", "A", "B", "C", "D")}))
                answers.append(dict(key, answer=row["answer"]))
    assert len(questions) == 200 and len({q["question"].strip() for q in questions}) == 200
    files = {"备用考卷.csv": csv_bytes(questions), "标准答案.csv": csv_bytes(answers)}
    meta = {
        "名称": "C-Eval 备用卷", "来源": "https://huggingface.co/datasets/ceval/ceval-exam",
        "版本": VERSION, "划分": "val", "总题数": 200, "每科题数": 20,
        "选科理由": "选取正式卷以外的10个学科，每科20题。",
        "种子": SEED, "规则": "每科按 SHA-256(种子|subject|id) 的摘要升序排除正式卷、试跑和已选题中的重复题干后取前20题，再按原始 id 排序。排序仅使用标识。",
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

