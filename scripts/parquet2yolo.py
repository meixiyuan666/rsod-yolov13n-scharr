# -*- coding: utf-8 -*-
"""Convert HF parquet RSOD (fybhlhaaa/RSOD) to YOLO detection format.
Usage: python -I parquet2yolo.py <hf_dir> <out_dir>
Writes <out_dir>/{images,labels}/{train,val,test} + data.yaml + prints stats.
"""
import sys, os
sys.stdout.reconfigure(encoding='utf-8')
import pyarrow.parquet as pq

hf_dir, out = sys.argv[1], sys.argv[2]
SPLIT_MAP = {'train': 'train', 'validation': 'val', 'test': 'test'}
CLASSES = ['aircraft', 'oiltank', 'overpass', 'playground']  # will verify against path prefix

stats = {}
prefix2cat = {}
for hf_split, yolo_split in SPLIT_MAP.items():
    p = os.path.join(hf_dir, f'{hf_split}.parquet')
    t = pq.read_table(p)
    n_img, n_box, n_empty = 0, 0, 0
    per_class = {}
    for i in range(t.num_rows):
        img = t.column('image')[i].as_py()
        w, h = t.column('width')[i].as_py(), t.column('height')[i].as_py()
        objs = t.column('objects')[i].as_py() or {'bbox': [], 'category': []}
        fname = os.path.basename(img.get('path') or f'img_{i}.jpg')
        stem = os.path.splitext(fname)[0]
        # record class mapping evidence from filename prefix
        pref = fname.split('_')[0]
        for c in objs['category']:
            prefix2cat.setdefault((pref, int(c)), 0)
            prefix2cat[(pref, int(c))] += 1
        # write image
        img_dir = os.path.join(out, 'images', yolo_split)
        lbl_dir = os.path.join(out, 'labels', yolo_split)
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(lbl_dir, exist_ok=True)
        with open(os.path.join(img_dir, fname), 'wb') as f:
            f.write(img['bytes'])
        # write label: COCO xywh abs -> YOLO cx cy w h normalized
        lines = []
        for (x, y, bw, bh), c in zip(objs['bbox'], objs['category']):
            if bw <= 1 or bh <= 1:
                continue
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(w, x + bw), min(h, y + bh)
            if x2 - x1 <= 1 or y2 - y1 <= 1:
                continue
            cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
            lines.append(f"{int(c)} {cx:.6f} {cy:.6f} {(x2-x1)/w:.6f} {(y2-y1)/h:.6f}")
        with open(os.path.join(lbl_dir, stem + '.txt'), 'w') as f:
            f.write('\n'.join(lines))
        n_img += 1
        n_box += len(lines)
        if not lines:
            n_empty += 1
        for c in objs['category']:
            name = CLASSES[int(c)] if 0 <= int(c) < 4 else f'cat{c}'
            per_class[name] = per_class.get(name, 0) + 1
    stats[yolo_split] = dict(images=n_img, boxes=n_box, empty=n_empty, per_class=per_class)
    print(f"[{yolo_split}] images={n_img} boxes={n_box} empty_labels={n_empty} per_class={per_class}")

print('\nprefix->category evidence:')
for (pref, c), n in sorted(prefix2cat.items()):
    print(f'  {pref:12s} -> category {c}: {n} boxes')

total = sum(s['images'] for s in stats.values())
print(f'\nTOTAL images={total} boxes={sum(s["boxes"] for s in stats.values())}')

with open(os.path.join(out, 'data.yaml'), 'w') as f:
    f.write(f"""path: {out.replace(chr(92), '/')}
train: images/train
val: images/val
test: images/test
nc: 4
names:
  0: aircraft
  1: oiltank
  2: overpass
  3: playground
""")
print('data.yaml written to', os.path.join(out, 'data.yaml'))
