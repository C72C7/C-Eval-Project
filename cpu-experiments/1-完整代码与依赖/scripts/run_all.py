"""按顺序重跑全部正式实验（干净子集版本）。

用途：修正 dev 示例泄漏后，需要在新子集上重跑所有实验以保证数字一致、可比。
用法：
    py313\\python.exe scripts\\run_all.py          # 跑全部
    py313\\python.exe scripts\\run_all.py --only P0_baseline P_B1_fewshot1
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = Path(sys.executable)

# 顺序按"先便宜后昂贵"排，便于尽早发现问题
ORDER = [
    "configs/exp_p0_baseline.json",
    "configs/exp_pA1_strict_format.json",
    "configs/exp_pA3_role.json",
    "configs/exp_pB1_fewshot1.json",
    "configs/exp_pB2_fewshot3.json",
    "configs/exp_pC1_selfcheck.json",
    "configs/exp_pD0_single_t07.json",
    "configs/exp_final_B1_sc2.json",
    "configs/exp_final_B1_sc3.json",
    "configs/exp_pD1_sc5_t07.json",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()

    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["HF_HUB_OFFLINE"] = "1"

    for cfg in ORDER:
        exp_id = Path(cfg).stem
        if args.only and Path(cfg).stem not in args.only and exp_id not in args.only:
            continue
        t0 = time.time()
        log = ROOT / "logs" / f"{exp_id}.log"
        print(f"=== {exp_id} ===", flush=True)
        with log.open("wb") as f:
            rc = subprocess.call([str(PY), "scripts/run_eval.py", "--config", cfg], cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
        dt = time.time() - t0
        print(f"    exit={rc}  {dt/60:.1f} min", flush=True)
        if rc != 0:
            print("    FAILED — 停止后续（避免半截数据）", flush=True)
            sys.exit(rc)


if __name__ == "__main__":
    main()
