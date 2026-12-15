# -*- coding: utf-8 -*-
"""把 select_val_images.py 输出的成功/漏检/误检三图拼成一张横排三联图(报告图 3)。
Usage: python -I compose_cases.py <val_images_dir> <out_png>
"""
import glob
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")
import cv2  # noqa: E402
import numpy as np  # noqa: E402

src_dir, out_png = sys.argv[1], sys.argv[2]
files = {
    "success": sorted(glob.glob(os.path.join(src_dir, "*_success.jpg"))),
    "miss": sorted(glob.glob(os.path.join(src_dir, "*_miss.jpg"))),
    "falsepos": sorted(glob.glob(os.path.join(src_dir, "*_falsepos.jpg"))),
}
imgs = []
titles = {"success": "成功", "miss": "漏检", "falsepos": "误检"}
for key in ("success", "miss", "falsepos"):
    if not files[key]:
        raise SystemExit(f"missing {key} image in {src_dir}")
    img = cv2.imread(files[key][0])
    h = 420
    w = int(img.shape[1] * h / img.shape[0])
    img = cv2.resize(img, (w, h))
    # 标题条
    bar = np.full((46, w, 3), 252, dtype=np.uint8)
    cv2.putText(bar, f"{titles[key]}  {os.path.basename(files[key][0]).rsplit('_', 1)[0]}",
                (10, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (30, 30, 30), 2)
    imgs.append(np.vstack([bar, img]))
gap = np.full((imgs[0].shape[0], 12, 3), 255, dtype=np.uint8)
combo = np.hstack([imgs[0], gap, imgs[1], gap, imgs[2]])
cv2.imwrite(out_png, combo)
print("saved", out_png, combo.shape)
