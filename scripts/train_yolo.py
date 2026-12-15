# -*- coding: utf-8 -*-
"""Train YOLOv13-N on RSOD (CPU). Usage:
python -I train_yolo.py <data.yaml> <weights> <epochs> <imgsz> <batch> <run_name>
Prints timing + peak memory; results go to runs/<run_name>/.
"""
import sys, time, threading
sys.stdout.reconfigure(encoding='utf-8')

data_yaml, weights, epochs, imgsz, batch, run_name = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]

import psutil, torch
from ultralytics import YOLO

proc = psutil.Process()
peak = {'rss': 0}
stop = threading.Event()

def sample_mem():
    while not stop.is_set():
        try:
            rss = proc.memory_info().rss
            sysmem = psutil.virtual_memory().used
            peak['rss'] = max(peak['rss'], rss)
            peak['sys'] = max(peak.get('sys', 0), sysmem)
        except Exception:
            pass
        stop.wait(2)

t = threading.Thread(target=sample_mem, daemon=True)
t.start()

print(f'torch {torch.__version__} | cuda available: {torch.cuda.is_available()}')
print(f'cpu: {torch.get_num_threads()} torch threads | dataset: {data_yaml}')
print(f'config: model={weights} epochs={epochs} imgsz={imgsz} batch={batch} seed=42')

model = YOLO(weights)
t0 = time.time()
results = model.train(
    data=data_yaml,
    epochs=epochs,
    imgsz=imgsz,
    batch=batch,
    device='cpu',
    workers=4,
    seed=42,
    patience=0,              # no early stop, we want exactly N epochs
    name=run_name,
    exist_ok=True,
    verbose=True,
    plots=True,
)
elapsed = time.time() - t0
stop.set()

print(f'\n===TRAIN DONE=== elapsed_sec={elapsed:.0f} ({elapsed/60:.1f} min, {elapsed/epochs:.1f} s/epoch avg)')
print(f'peak proc RSS: {peak["rss"]/1e9:.2f} GB | peak system used: {peak.get("sys",0)/1e9:.2f} GB')
print(f'save_dir: {model.trainer.save_dir}')

# final validation metrics
metrics = model.val()
m = metrics.box
print(f'===VAL=== mAP50={m.map50:.4f} mAP50-95={m.map:.4f}')
for i, name in metrics.names.items():
    print(f'  class {i} ({name}): AP50={m.ap50[i]:.4f} AP={m.ap[i]:.4f}')
