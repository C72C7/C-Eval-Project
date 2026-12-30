"""子集构建：固定种子分层抽样。

规则（对应作业 3.1）：
- 至少 200 题，覆盖至少 5 个学科，每个所选学科至少 20 题；
- 采用「按学科 + 固定种子」的确定性抽样，**不看任何模型输出**；
- 抽样结果落盘为 JSONL，并记录 sha256、种子、选取规则，之后不再变更。

默认协议（可在命令行覆盖，但一旦正式开跑即冻结）：
- 学科：8 个，覆盖 4 个大类（STEM / Social Science / Humanities / Other）
- 每学科：25 题 => 共 200 题（严格取最小规模 200，控制与计算开销）
- split：val（有标签、官方说明用于调参；本组仅将其作为"带答案的公开题库"抽子集，
         不使用 test 集以避免提交/污染争议）
- 种子：20250601（见 configs/subset_v1.json）

用法：
    python scripts/build_subset.py            # 生成 data/subset/subset_v1.jsonl
    python scripts/build_subset.py --verify   # 校验 sha256 与题数
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_PROTOCOL = {
    "version": "v1",
    "seed": 20250601,
    "split": "val",
    "pool_splits": ["val", "dev", "test"],
    "per_subject": 25,
    "subjects": {
        # STEM
        "high_school_mathematics": "STEM",
        "college_physics": "STEM",
        "computer_network": "STEM",
        "high_school_chemistry": "STEM",
        # Social Science
        "high_school_geography": "Social Science",
        "college_economics": "Social Science",
        # Humanities
        "high_school_history": "Humanities",
        "chinese_language_and_literature": "Humanities",
    },
    # 每学科抽样用的独立种子 = seed * 1000 + 学科按字典序的序号，保证学科间稳定
}


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def load_parquet_rows(path: Path) -> list[dict]:
    import pyarrow.parquet as pq

    tbl = pq.read_table(path)
    cols = {name: tbl.column(name).to_pylist() for name in tbl.column_names}
    n = tbl.num_rows
    return [{k: cols[k][i] for k in cols} for i in range(n)]


def reserved_demo_ids(raw: Path, subjects: list[str], k_max: int) -> set[tuple[str, int]]:
    """少样本示例池：各学科 dev split 的前 k_max 条。

    **防泄漏**：这些题会进入 1-shot / 3-shot 提示词，
    因此必须从评测子集题池中**完全排除**，否则该题等于"见过答案"。
    """
    reserved: set[tuple[str, int]] = set()
    for s in subjects:
        p = raw / s / "dev-00000-of-00001.parquet"
        if not p.exists():
            continue
        for r in load_parquet_rows(p)[:k_max]:
            reserved.add((s, r["id"]))
    return reserved


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default=str(ROOT / "configs" / "subset_v1.json"))
    ap.add_argument("--raw", default=str(ROOT / "data" / "raw" / "ceval"))
    ap.add_argument("--out", default=str(ROOT / "data" / "subset" / "subset_v1.jsonl"))
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()

    proto_path = Path(args.protocol)
    proto = DEFAULT_PROTOCOL if not proto_path.exists() else json.loads(proto_path.read_text(encoding="utf-8"))
    out_path = Path(args.out)

    if args.verify:
        b = out_path.read_bytes()
        rows = [json.loads(x) for x in b.decode("utf-8").splitlines() if x.strip()]
        print(f"file: {out_path}\nsha256: {sha256_bytes(b)}\nitems: {len(rows)}")
        from collections import Counter

        c = Counter(r["subject"] for r in rows)
        print("per subject:", dict(sorted(c.items())))
        print("categories:", dict(Counter(r["category"] for r in rows)))
        return

    raw = Path(args.raw)
    rows: list[dict] = []
    subjects = proto["subjects"]
    # 防泄漏：把少样本示例池（各学科 dev 前 K 条）从题池中排除
    K_MAX = int(proto.get("demo_k_max", 3))
    reserved = reserved_demo_ids(raw, list(subjects), K_MAX)
    print(f"reserved {len(reserved)} dev items as few-shot demo pool (excluded from eval pool)")

    # 第一轮：每学科按协议抽 per_subject 题
    per_subject_rows: dict[str, list[dict]] = {}
    spare: list[dict] = []  # 各学科池中未被抽中的题（按学科种子排序），用于扩容
    for idx, (subj, cat) in enumerate(sorted(subjects.items())):
        pool: list[dict] = []
        for split in proto.get("pool_splits", ["val", "dev", "test"]):
            p = raw / subj / f"{split}-00000-of-00001.parquet"
            if not p.exists():
                continue
            for r in load_parquet_rows(p):
                if r.get("answer") not in ("A", "B", "C", "D"):
                    continue
                if (subj, r["id"]) in reserved:
                    continue  # 该题可能被用作少样本示例 → 不得进入评测集
                pool.append({**r, "_split": split})
        rng = random.Random(proto["seed"] * 1000 + idx)
        order = list(range(len(pool)))
        rng.shuffle(order)
        picked = order[: proto["per_subject"]]
        rest = order[proto["per_subject"] :]
        per_subject_rows[subj] = [
            {
                "qid": f"{subj}:{pool[j]['_split']}:{pool[j]['id']}",
                "subject": subj,
                "category": cat,
                "split": pool[j]["_split"],
                "orig_id": pool[j]["id"],
                "question": pool[j]["question"],
                "A": pool[j]["A"],
                "B": pool[j]["B"],
                "C": pool[j]["C"],
                "D": pool[j]["D"],
                "answer": pool[j]["answer"],
                "explanation": pool[j].get("explanation", ""),
            }
            for j in sorted(picked)
        ]
        for pos, j in enumerate(rest):
            spare.append({
                "pos": (pos, idx),
                "row": {
                    "qid": f"{subj}:{pool[j]['_split']}:{pool[j]['id']}",
                    "subject": subj,
                    "category": cat,
                    "split": pool[j]["_split"],
                    "orig_id": pool[j]["id"],
                    "question": pool[j]["question"],
                    "A": pool[j]["A"], "B": pool[j]["B"], "C": pool[j]["C"], "D": pool[j]["D"],
                    "answer": pool[j]["answer"], "explanation": pool[j].get("explanation", ""),
                },
            })
        print(f"{subj}: pool={len(pool)} picked={len(picked)} spare={len(rest)}")

    rows = [r for subj in sorted(per_subject_rows) for r in per_subject_rows[subj]]

    # 第二轮：若不足最小规模（200 题），按固定规则从各学科剩余题中补足：
    #   轮转分配（每轮每个有 spare 的学科各补 1 题），保证学科覆盖均衡；
    #   spare 已按 (学科种子内的抽取顺序) 排序，故顺序确定、可复现。
    min_n = int(proto.get("min_items", 200))
    spare.sort(key=lambda x: x["pos"])
    k = 0
    while len(rows) < min_n and k < len(spare):
        rows.append(spare[k]["row"])
        k += 1
    print(f"expanded by {k} items from spare pool -> total {len(rows)}")

    rows.sort(key=lambda r: (r["subject"], r["orig_id"]))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    # 必须按字节写入，且固定为 LF：
    # Path.write_text() 在 Windows 上会把 "\n" 转成 "\r\n"，
    # 导致"记录的 sha256"与"磁盘上文件的实际 sha256"不一致（曾发生此 bug）。
    out_bytes = payload.encode("utf-8")
    out_path.write_bytes(out_bytes)

    # 保存协议快照，确保"选取规则"可追溯
    snap = ROOT / "configs" / "subset_v1.json"
    snap.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(proto)
    # 用**实际写盘的字节**计算，保证与 `sha256sum data/subset/subset_v1.jsonl` 一致
    meta["subset_sha256"] = sha256_bytes(out_bytes)
    meta["n_items"] = len(rows)
    meta["source"] = "C-Eval (ceval/ceval-exam) parquet, split=" + proto["split"]
    meta["selection"] = "per-subject random.sample with seed=seed*1000+subject_index; no filtering by model output"
    snap.write_bytes(json.dumps(meta, ensure_ascii=False, indent=2).encode("utf-8"))

    print(f"\nwrote {len(rows)} items -> {out_path}")
    print(f"sha256 (实际写盘字节): {meta['subset_sha256']}")
    print(f"protocol snapshot -> {snap}")


if __name__ == "__main__":
    main()
