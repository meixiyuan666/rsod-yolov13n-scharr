# -*- coding: utf-8 -*-
"""结课消融训练: baseline vs +ScharrEdge, 唯一变量 = 是否插入边缘先验模块。

Usage:
python -I train_ablation.py <arm> <seed> <epochs> <run_name>
  arm: base   -> YOLOv13-N (yolov13n.pt, 同 W3 baseline)
       scharr -> YOLOv13-N + ScharrEdge (yolov13n-scharr.yaml, COCO 权重索引重映射加载)

其余配置与 W3 完全一致: imgsz=640, batch=8, device=cpu, workers=4, patience=0, seed=<seed>。
"""
import re
import sys
import threading
import time

sys.stdout.reconfigure(encoding="utf-8")

arm, seed, epochs, run_name = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]

import psutil  # noqa: E402
import torch  # noqa: E402
from ultralytics import YOLO  # noqa: E402
from ultralytics.utils.torch_utils import intersect_dicts  # noqa: E402

import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "datasets", "rsod", "data.yaml")
PRETRAINED = os.path.join(ROOT, "yolov13n.pt")


def remap_key(key):
    """ScharrEdge 插在 index 2, 原层号 >=2 的权重整体 +1。"""
    m = re.match(r"model\.(\d+)\.(.*)", key)
    if m:
        idx, rest = int(m.group(1)), m.group(2)
        return f"model.{idx + 1}.{rest}" if idx >= 2 else key
    return key


proc = psutil.Process()
peak = {"rss": 0}
stop = threading.Event()


def sample_mem():
    while not stop.is_set():
        try:
            peak["rss"] = max(peak["rss"], proc.memory_info().rss)
        except Exception:
            pass
        stop.wait(2)


t = threading.Thread(target=sample_mem, daemon=True)
t.start()

print(f"torch {torch.__version__} | cuda: {torch.cuda.is_available()} | arm={arm} seed={seed} epochs={epochs}")

if arm == "base":
    model = YOLO(PRETRAINED)
    print("init: YOLO('yolov13n.pt') — 与 W3 baseline 相同")
elif arm == "scharr":
    model = YOLO("yolov13n-scharr.yaml")
    csd = torch.load(PRETRAINED, map_location="cpu")["model"].float().state_dict()
    csd2 = {remap_key(k): v for k, v in csd.items()}
    matched = intersect_dicts(csd2, model.model.state_dict())
    model.model.load_state_dict(matched, strict=False)
    # 关键: YOLO.train() 只在 self.ckpt 为真时才把当前模型权重传给 trainer
    # (官方 .load() 走文件路径时会设置 ckpt; 直接 load_state_dict 不会)
    model.ckpt = {"model": model.model}
    print(f"init: yaml build + COCO weights remapped, transferred {len(matched)} items")
else:
    raise SystemExit(f"unknown arm: {arm}")

p_total = sum(p.numel() for p in model.model.parameters())
print(f"trainable params: {p_total:,}")

t0 = time.time()
model.train(
    data=DATA,
    epochs=epochs,
    imgsz=640,
    batch=8,
    device="cpu",
    workers=4,
    seed=seed,
    patience=0,
    project=os.path.join(ROOT, "runs", "detect"),
    name=run_name,
    exist_ok=True,
    verbose=True,
    plots=True,
)
elapsed = time.time() - t0
stop.set()

print(f"\n===TRAIN DONE=== {run_name} elapsed_sec={elapsed:.0f} ({elapsed / 60:.1f} min, {elapsed / epochs:.1f} s/epoch)")
print(f"peak proc RSS: {peak['rss'] / 1e9:.2f} GB")
print(f"save_dir: {model.trainer.save_dir}")

metrics = model.val(
    project=os.path.join(ROOT, "runs", "detect"),
    name=f"{run_name}_final_val",
    exist_ok=True,
)
m = metrics.box
print(f"===VAL=== {run_name} seed={seed} mAP50={m.map50:.4f} mAP50-95={m.map:.4f} P={m.mp:.4f} R={m.mr:.4f}")
for i, name in metrics.names.items():
    print(f"  class {i} ({name}): AP50={m.ap50[i]:.4f} AP={m.ap[i]:.4f}")
