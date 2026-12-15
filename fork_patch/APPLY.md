# fork 补丁应用说明

本目录包含对官方 iMoonLab/YOLOv13 fork(ultralytics 8.3.63)的全部修改。
共 4 处:2 个新文件 + 2 处一行插入 + 1 处 NumPy 2 兼容(一行,继承自 W3)。

先获取官方代码(二选一):

```bash
# 方式 A: 直连
git clone https://github.com/iMoonLab/YOLOv13.git yolov13_repo

# 方式 B: GitHub 直连不可用时, fastly CDN 镜像逐文件获取后
# 用 git blob SHA-1 对 api.github.com 的官方文件树校验(W3 复现日志第四节)
```

然后:

## 1. 新文件(直接复制)

| 本目录文件 | 复制到 fork 内路径 |
|---|---|
| `scharr.py` | `ultralytics/nn/modules/scharr.py` |
| `yolov13-scharr.yaml` | `ultralytics/cfg/models/v13/yolov13-scharr.yaml` |

## 2. 一行插入 × 2(注册模块)

**文件 `ultralytics/nn/modules/__init__.py`:**

(a) import 区(`from .transformer import (` 的上一行)插入:

```python
from .scharr import ScharrEdge
```

(b) 文件末尾 `__all__` 列表中 `"DSConv"` 之后追加一项:

```python
    "ScharrEdge"
```

**文件 `ultralytics/nn/tasks.py`:**

顶部 `from ultralytics.nn.modules import (...)` 的导入列表中,`DSC3k2` 之后追加:

```python
    ScharrEdge
```

## 3. NumPy 2.x 兼容(一行,官方 fork 未修)

**文件 `ultralytics/utils/metrics.py`**,`compute_ap` 函数内(约 529 行)将:

```python
np.trapz(...)
```

替换为:

```python
(np.trapezoid if hasattr(np, "trapezoid") else np.trapz)(...)
```

(NumPy 2.0 移除 `np.trapz`,改名 `np.trapezoid`;不改会在首轮验证的 AP 计算处崩溃。)

## 4. 安装

```bash
pip install -e ./yolov13_repo --no-deps --no-build-isolation
```

依赖按 fork 的 requirements.txt 用现有环境满足(CPU 版 PyTorch 即可)。

## 验证补丁生效

```bash
python -I -c "
from ultralytics import YOLO
import torch, re
m = YOLO('yolov13n-scharr.yaml')
assert sum(p.numel() for p in m.model.parameters()) == 2494151  # nc=80 口径, 与 baseline 相等
print('patch ok, layer2 =', type(m.model.model[2]).__name__, '| trainable params in layer2 =', sum(p.numel() for p in m.model.model[2].parameters()))
"
```

应输出 `patch ok, layer2 = ScharrEdge | trainable params in layer2 = 0`。
