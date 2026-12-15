# -*- coding: utf-8 -*-
"""结课消融训练队列: 顺序跑 3 轮全量(50 epoch), 已完成的自动跳过。
中断后重新运行本脚本即可续跑(按 results.csv 行数 + best.pt 判断完成)。

Usage: python -I queue_runs.py
"""
import os
import subprocess
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(ROOT, "scripts")

QUEUE = [
    # (arm, seed, run_name) — 顺序即优先级
    ("scharr", 42, "scharr_s42"),
    ("base", 43, "base_s43"),
    ("scharr", 43, "scharr_s43"),
]
EPOCHS = 50


def done(run_name):
    csv = os.path.join(ROOT, "runs", "detect", run_name, "results.csv")
    best = os.path.join(ROOT, "runs", "detect", run_name, "weights", "best.pt")
    if not (os.path.exists(csv) and os.path.exists(best)):
        return False
    with open(csv, "r", encoding="utf-8") as f:
        rows = sum(1 for _ in f) - 1  # minus header
    return rows >= EPOCHS


for arm, seed, name in QUEUE:
    if done(name):
        print(f"[queue] {name} already complete, skip", flush=True)
        continue
    print(f"[queue] start {name} (arm={arm} seed={seed} epochs={EPOCHS}) at {time.strftime('%H:%M:%S')}", flush=True)
    t0 = time.time()
    r = subprocess.run(
        [sys.executable, "-I", "train_ablation.py", arm, str(seed), str(EPOCHS), name],
        cwd=SCRIPTS,
    )
    dt = (time.time() - t0) / 60
    print(f"[queue] {name} exited rc={r.returncode} after {dt:.1f} min at {time.strftime('%H:%M:%S')}", flush=True)
    if r.returncode != 0:
        print(f"[queue] ABORT: {name} failed, stopping queue", flush=True)
        sys.exit(1)

print("[queue] ALL RUNS COMPLETE", flush=True)
