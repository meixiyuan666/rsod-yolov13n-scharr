# -*- coding: utf-8 -*-
"""CPU 推理速度基准: 对指定 run 的 best.pt 跑 batch=1 标准验证, 记录
参数量 / GFLOPs / 每图 preprocess-inference-postprocess 毫秒 / FPS。

Usage: python -I benchmark_fps.py <run_name> [<run_name> ...]
结果写入 runs/detect/<run_name>/fps.json 并打印。
"""
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "datasets", "rsod", "data.yaml")

from ultralytics import YOLO  # noqa: E402

out = {}
for run in sys.argv[1:]:
    best = os.path.join(ROOT, "runs", "detect", run, "weights", "best.pt")
    if not os.path.exists(best):
        print(f"[skip] {best} not found")
        continue
    model = YOLO(best)
    n_params = sum(p.numel() for p in model.model.parameters())
    # model.info() 打印 layers/params/GFLOPs; thop 不统计 ScharrEdge 的功能性 conv, 如实注明
    model.info()
    metrics = model.val(
        data=DATA,
        imgsz=640,
        batch=1,
        device="cpu",
        project=os.path.join(ROOT, "runs", "detect"),
        name=f"{run}_fps_val",
        exist_ok=True,
        verbose=False,
        plots=False,
    )
    sp = metrics.speed  # ms per image
    inf_fps = 1000.0 / sp["inference"]
    e2e = sp["preprocess"] + sp["inference"] + sp["postprocess"]
    e2e_fps = 1000.0 / e2e
    m = metrics.box
    out[run] = {
        "params": n_params,
        "speed_ms": {k: round(v, 2) for k, v in sp.items() if isinstance(v, (int, float))},
        "inference_fps": round(inf_fps, 2),
        "end_to_end_fps": round(e2e_fps, 2),
        "map50": round(float(m.map50), 4),
        "map50_95": round(float(m.map), 4),
    }
    print(f"[fps] {run}: {sp['inference']:.1f} ms/img inference -> {inf_fps:.1f} FPS "
          f"(e2e {e2e_fps:.1f} FPS), params {n_params:,}, mAP50 {m.map50:.4f}")
    with open(os.path.join(ROOT, "runs", "detect", run, "fps.json"), "w", encoding="utf-8") as f:
        json.dump(out[run], f, indent=2)

print(json.dumps(out, indent=2))
