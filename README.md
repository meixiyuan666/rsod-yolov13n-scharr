# RSOD-YOLOv13N-ScharrEdge:零参数浅层边缘先验的对照实验

科研赛道 A 组(遥感轻量目标检测)· 结课 · 闵筱雅

**一句话**:在 YOLOv13-N 浅层(第一个 DS-C3k2 输入端)嫁接固定核 Scharr 边缘先验模块
(零可训练参数),在 RSOD 上与原版做同配置、双 seed 的对照实验。
报告与全部结论见 `结课-闵筱雅-科研.md` / 提交版 PDF。

## 环境

| 项 | 值 |
|---|---|
| OS | Windows 11 / 任何能跑 PyTorch 的系统 |
| Python | 3.12.10 |
| PyTorch | 2.15.0+cpu(无 N 卡也可完整复现,单轮约 3.5 h) |
| 框架 | iMoonLab/YOLOv13 fork(ultralytics 8.3.63)+ 本仓库 `fork_patch/` |

## 复现步骤

### 1. 代码

取官方 fork,按 `fork_patch/APPLY.md` 应用 4 处修改(2 个新文件 + 2 处一行插入 +
1 处 NumPy 2 兼容),然后 `pip install -e ./yolov13_repo --no-deps --no-build-isolation`。

### 2. 权重

下载官方 `yolov13n.pt`(COCO 预训练;sha256
`6653035017b0f111f80ec11ed914874ea85699b104aeac1e46e517d16889d6b7`,10,570,688 B,
建议双源校验后使用)。

### 3. 数据(RSOD)

```bash
curl -L -o train.parquet      https://hf-mirror.com/datasets/fybhlhaaa/RSOD/resolve/main/data/train-00000-of-00001.parquet
curl -L -o validation.parquet https://hf-mirror.com/datasets/fybhlhaaa/RSOD/resolve/main/data/validation-00000-of-00001.parquet
curl -L -o test.parquet       https://hf-mirror.com/datasets/fybhlhaaa/RSOD/resolve/main/data/test-00000-of-00001.parquet
# 校验(字节数 / sha256 前 16 位):
#   train 210,723,942 B  90b3b2b1efedb91e
#   validation 44,222,203 B 85f3f0d8c7eee3cd
#   test 45,990,011 B    62bd459089eb6608

python -I scripts/parquet2yolo.py <parquet目录> datasets/rsod   # 转 YOLO 格式
# datasets/rsod/data.yaml 已在 scripts/data.yaml, train 654 / val 138 / test 144
```

### 4. 训练(消融:唯一变量 = 是否插入 ScharrEdge)

```bash
cd scripts
# baseline(seed 42 = W3 原始复现; seed 43 = 消融第二种子)
python -I train_ablation.py base   42 50 w3_full    # 或 W3 的 train_yolo.py
python -I train_ablation.py base   43 50 base_s43
# 改进版(COCO 权重自动索引重映射加载, 898/899 项迁移)
python -I train_ablation.py scharr 42 50 scharr_s42
python -I train_ablation.py scharr 43 50 scharr_s43
# 也可以一次排队: python -I queue_runs.py(已完成的 run 自动跳过)
```

每轮:imgsz=640、batch=8、epochs=50、patience=0、workers=4、FP32、CPU 约 3.5 h、内存 ~4.3 GB。

### 5. 评测、测速、图表(报告所有数字的出处)

```bash
python -I extract_metrics.py w3_full base_s43 scharr_s42 scharr_s43   # 主表/逐类表 → runs/detect/<run>/metrics.json
python -I benchmark_fps.py  w3_full scharr_s42                        # FPS(batch=1 单图延迟)→ fps.json
python -I select_val_images.py ../runs/detect/scharr_s42/weights/best.pt ../datasets/rsod ../val_images_scharr
python -I make_figures.py                                             # 图 1/图 2 → report_assets/
python -I make_report.py                                              # 生成结课报告 docx + md
```

## 目录结构

```
fork_patch/     对官方 fork 的 4 处修改(APPLY.md + 2 个新文件)
scripts/        全部可复现脚本(数据转换/训练/评测/测速/图表/报告)
runs/detect/    每个 run 的 results.csv(逐轮)、args.yaml、metrics.json、fps.json
report_assets/  报告图表
docs/           数据集卡(W3)、复现日志(结课消融)
结课-闵筱雅-科研.md  报告(Markdown 版)
```

权重文件(best.pt)未入库(体积),按第 4 步命令重训即可;`runs/detect/*/metrics.json`
等日志记录了报告中的每一个数字,`docs/复现日志-结课消融.md` 记录环境、命令、耗时与报错时间线。

## 结果速览(数字以 runs/ 内日志为准)

见 `结课-闵筱雅-科研.md` 表 1 / 表 2,以及 `runs/detect/*/metrics.json`。

## 许可与引用

- 代码修改部分遵循 ultralytics AGPL-3.0;ScharrEdge 模块与脚本可自由用于学习。
- RSOD 数据集:武汉大学 RSIA-LIESMARS-WHU,学术使用需引用其论文(见数据集卡)。
- YOLOv13:iMoonLab,arXiv:2506.17733。
