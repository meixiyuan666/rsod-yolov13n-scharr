# -*- coding: utf-8 -*-
"""Pick 3 val images (success / miss / false-positive) and render GT vs predictions.
Usage: python -I select_val_images.py <weights> <data_root> <out_dir>
GT boxes drawn green, predictions red (with confidence).
"""
import sys, os, glob, random
sys.stdout.reconfigure(encoding='utf-8')
import cv2
import numpy as np
from ultralytics import YOLO

weights, root, out_dir = sys.argv[1], sys.argv[2], sys.argv[3]
CLASSES = ['aircraft', 'oiltank', 'overpass', 'playground']
CONF = 0.25
IOU_MATCH = 0.5

os.makedirs(out_dir, exist_ok=True)
model = YOLO(weights)
random.seed(0)

def load_gt(stem):
    p = os.path.join(root, 'labels', 'val', stem + '.txt')
    boxes = []
    img_p = None
    for ext in ['.jpg', '.png']:
        cand = os.path.join(root, 'images', 'val', stem + ext)
        if os.path.exists(cand):
            img_p = cand
            break
    img = cv2.imread(img_p)
    H, W = img.shape[:2]
    for line in open(p):
        c, cx, cy, w, h = line.split()
        c = int(c); cx, cy, w, h = float(cx), float(cy), float(w), float(h)
        x1, y1 = (cx - w/2) * W, (cy - h/2) * H
        x2, y2 = (cx + w/2) * W, (cy + h/2) * H
        boxes.append((c, x1, y1, x2, y2))
    return img, img_p, boxes, (W, H)

def iou(a, b):
    ax1, ay1, ax2, ay2 = a; bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2-ix1), max(0, iy2-iy1)
    inter = iw * ih
    ua = (ax2-ax1)*(ay2-ay1) + (bx2-bx1)*(by2-by1) - inter
    return inter/ua if ua > 0 else 0

def analyze(stem):
    img, img_p, gts, size = load_gt(stem)
    res = model.predict(img_p, conf=CONF, verbose=False, imgsz=640)[0]
    preds = []
    for b in res.boxes:
        c = int(b.cls.item()); conf = float(b.conf.item())
        x1, y1, x2, y2 = [float(v) for v in b.xyxy[0].tolist()]
        preds.append((c, x1, y1, x2, y2, conf))
    # greedy match preds->gts by IoU (same class)
    tp_flags = [False]*len(preds)
    gt_matched = [False]*len(gts)
    order = sorted(range(len(preds)), key=lambda i: -preds[i][5])
    for pi in order:
        pc = preds[pi][:5]
        best_j, best_iou = -1, IOU_MATCH
        for gj, g in enumerate(gts):
            if gt_matched[gj] or g[0] != pc[0]:
                continue
            v = iou(pc[1:], g[1:])
            if v >= best_iou:
                best_iou, best_j = v, gj
        if best_j >= 0:
            gt_matched[best_j] = True
            tp_flags[pi] = True
    tp = sum(tp_flags)
    fn = len(gts) - sum(gt_matched)
    fp = sum(1 for f in tp_flags if not f)
    return dict(stem=stem, img=img, img_p=img_p, gts=gts, preds=preds, tp=tp, fn=fn, fp=fp,
                fn_boxes=[g for gj, g in enumerate(gts) if not gt_matched[gj]],
                fp_boxes=[preds[pi] for pi in range(len(preds)) if not tp_flags[pi]])

stems = sorted(os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(root, 'labels', 'val', '*.txt')))
print(f'analyzing {len(stems)} val images at conf={CONF}...')
recs = [analyze(s) for s in stems]

perfect = [r for r in recs if r['fn'] == 0 and r['fp'] == 0 and r['tp'] >= 2]
miss = [r for r in recs if r['fn'] >= 1 and r['tp'] >= 1]
fpimg = [r for r in recs if r['fp'] >= 1 and r['tp'] >= 1]
print(f'perfect: {len(perfect)} | with-miss: {len(miss)} | with-fp: {len(fpimg)}')

def draw(r, note):
    img = r['img'].copy()
    for c, x1, y1, x2, y2 in r['gts']:
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 200, 0), 2)
        cv2.putText(img, f'GT {CLASSES[c]}', (int(x1), max(12, int(y1)-4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 0), 1)
    for c, x1, y1, x2, y2, conf in r['preds']:
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
        cv2.putText(img, f'{CLASSES[c]} {conf:.2f}', (int(x1), int(y2)+14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
    out_p = os.path.join(out_dir, f'{r["stem"]}_{note}.jpg')
    cv2.imwrite(out_p, img)
    return out_p

# success: perfect image with most objects
succ = max(perfect, key=lambda r: r['tp']) if perfect else max(recs, key=lambda r: r['tp']-r['fn']-r['fp'])
p1 = draw(succ, 'success')
# miss: clear missed boxes, prefer >=2 FN and larger total missed area
def miss_score(r):
    return sum((g[3]-g[1])*(g[4]-g[2]) for g in r['fn_boxes'])
m = max(miss, key=miss_score) if miss else max(recs, key=lambda r: r['fn'])
p2 = draw(m, 'miss')
# fp: confident false positive
f = max(fpimg, key=lambda r: max([b[5] for b in r['fp_boxes']], default=0)) if fpimg else max(recs, key=lambda r: r['fp'])
p3 = draw(f, 'falsepos')

for name, r, p in [('SUCCESS', succ, p1), ('MISS', m, p2), ('FALSE-POS', f, p3)]:
    fn_cls = [CLASSES[c] for c, *_ in r['fn_boxes']]
    fp_cls = [(CLASSES[c], round(conf, 2)) for c, *_, conf in r['fp_boxes']]
    print(f'{name}: {r["stem"]}  TP={r["tp"]} FN={r["fn"]} FP={r["fp"]}  missed={fn_cls}  falsepos={fp_cls}')
    print(f'   -> {p}')
