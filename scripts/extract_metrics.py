# -*- coding: utf-8 -*-
"""结课主表数据提取: 对每个 run 的 best.pt 重跑标准验证(batch=16, 与 W3 口径一致),
落盘 metrics.json(总体 + 每类 AP50 / AP50-95 + P / R + 速度)。

Usage: python -I extract_metrics.py <run_name> [<run_name> ...]
结果写入 runs/detect/<run_name>/metrics.json, 并汇总打印。
"""
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "datasets", "rsod", "data.yaml")

from ultralytics import YOLO  # noqa: E402

summary = {}
for run in sys.argv[1:]:
    best = os.path.join(ROOT, "runs", "detect", run, "weights", "best.pt")
    if not os.path.exists(best):
        print(f"[skip] {best} not found")
        continue
    model = YOLO(best)
    n_params = sum(p.numel() for p in model.model.parameters())
    metrics = model.val(
        data=DATA,
        imgsz=640,
        batch=16,
        device="cpu",
        project=os.path.join(ROOT, "runs", "detect"),
        name=f"{run}_final_val",
        exist_ok=True,
        verbose=False,
        plots=True,
    )
    m = metrics.box
    per_class = {
        metrics.names[i]: {"AP50": round(float(m.ap50[i]), 4), "AP50_95": round(float(m.ap[i]), 4)}
        for i in range(len(metrics.names))
    }
    rec = {
        "params": n_params,
        "mAP50": round(float(m.map50), 4),
        "mAP50_95": round(float(m.map), 4),
        "precision": round(float(m.mp), 4),
        "recall": round(float(m.mr), 4),
        "per_class": per_class,
        "speed_ms_batch16": {k: round(float(v), 2) for k, v in metrics.speed.items() if isinstance(v, (int, float))},
    }
    with open(os.path.join(ROOT, "runs", "detect", run, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(rec, f, ensure_ascii=False, indent=2)
    summary[run] = rec
    print(f"[metrics] {run}: mAP50={rec['mAP50']:.4f} mAP50-95={rec['mAP50_95']:.4f} "
          f"P={rec['precision']:.4f} R={rec['recall']:.4f} params={n_params:,}")
    for cname, cvals in per_class.items():
        print(f"    {cname:<10} AP50={cvals['AP50']:.4f} AP50-95={cvals['AP50_95']:.4f}")

print(json.dumps(summary, ensure_ascii=False, indent=2))
