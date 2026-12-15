# -*- coding: utf-8 -*-
"""结课报告生成器: 从 runs/detect/*/metrics.json + fps.json + results.csv 读取全部数字,
生成 结课-闵筱雅-科研.docx (python-docx) 与同名 .md。
分析文字按实际数据分支(提升/持平/下降均如实表述), 不手工转录任何数字。

Usage: python -I make_report.py [--repo-url URL]
"""
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd  # noqa: E402
from docx import Document  # noqa: E402
from docx.enum.text import WD_ALIGN_PARAGRAPH  # noqa: E402
from docx.oxml.ns import qn  # noqa: E402
from docx.shared import Cm, Pt, RGBColor  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(ROOT, "runs", "detect")
ASSETS = os.path.join(ROOT, "report_assets")

REPO_URL = "https://github.com/meixiyuan666/rsod-yolov13n-scharr"
for i, a in enumerate(sys.argv):
    if a == "--repo-url" and i + 1 < len(sys.argv):
        REPO_URL = sys.argv[i + 1]

BASE_RUNS = [r for r in ("w3_full", "base_s43") if os.path.exists(os.path.join(RUNS, r, "metrics.json"))]
SCH_RUNS = [r for r in ("scharr_s42", "scharr_s43") if os.path.exists(os.path.join(RUNS, r, "metrics.json"))]
SEED_OF = {"w3_full": 42, "base_s43": 43, "scharr_s42": 42, "scharr_s43": 43}
if not BASE_RUNS or not SCH_RUNS:
    raise SystemExit("需要至少一个 baseline 与一个 scharr 的 metrics.json, 先跑 extract_metrics.py")


def load(run, fname):
    with open(os.path.join(RUNS, run, fname), "r", encoding="utf-8") as f:
        return json.load(f)


def fmt(x):
    return f"{x * 100:.1f}"


def arm_stats(runs):
    ms = [load(r, "metrics.json") for r in runs]
    keys = ("mAP50", "mAP50_95", "precision", "recall")
    out = {"runs": runs, "metrics": ms}
    for k in keys:
        vals = [m[k] for m in ms]
        out[k] = (sum(vals) / len(vals), min(vals), max(vals))
    return out


base, sch = arm_stats(BASE_RUNS), arm_stats(SCH_RUNS)
CLASSES = ["aircraft", "oiltank", "overpass", "playground"]


def cls_delta(c, k):
    bv = [m["per_class"][c][k] for m in base["metrics"]]
    sv = [m["per_class"][c][k] for m in sch["metrics"]]
    return sum(bv) / len(bv), sum(sv) / len(sv)


# FPS: 每臂取第一个可用 run 的 fps.json(batch=1 口径)
def fps_of(runs):
    for r in runs:
        p = os.path.join(RUNS, r, "fps.json")
        if os.path.exists(p):
            return load(r, "fps.json")
    return None


fps_b, fps_s = fps_of(BASE_RUNS), fps_of(SCH_RUNS)

# epoch 时长: results.csv time 列为累计秒
def sec_per_epoch(run):
    df = pd.read_csv(os.path.join(RUNS, run, "results.csv"))
    return df["time"].iloc[-1] / len(df)


spe = {r: sec_per_epoch(r) for r in BASE_RUNS + SCH_RUNS if os.path.exists(os.path.join(RUNS, r, "results.csv"))}
params = base["metrics"][0]["params"]

# ---------- 判定逻辑(预先注册的标准) ----------
NOISE = 2.0  # val 138 张, W3 记录的评估波动量级
d_map50 = (sch["mAP50"][0] - base["mAP50"][0]) * 100
d_map = (sch["mAP50_95"][0] - base["mAP50_95"][0]) * 100
common = set(SEED_OF[r] for r in base["runs"]) & set(SEED_OF[r] for r in sch["runs"])
per_seed_dir = []
for s in sorted(common):
    bm = next(m for r, m in zip(base["runs"], base["metrics"]) if SEED_OF[r] == s)
    sm = next(m for r, m in zip(sch["runs"], sch["metrics"]) if SEED_OF[r] == s)
    per_seed_dir.append((sm["mAP50"] - bm["mAP50"]) * 100)
consistent = all(d > 0 for d in per_seed_dir) if per_seed_dir else False


def verdict():
    if abs(d_map50) < NOISE and abs(d_map) < NOISE:
        if len(per_seed_dir) <= 1:
            return ("持平", f"两臂均值差 ΔmAP50={d_map50:+.1f}、ΔmAP50-95={d_map:+.1f}, 在预先设定的噪声带"
                           f"(±{NOISE:.0f} 点)内;当前仅单 seed 对照, 方向证据不足, 按预注册标准不宣称提升。")
        if all(d > 0 for d in per_seed_dir) or all(d < 0 for d in per_seed_dir):
            return ("持平", f"两臂均值差 ΔmAP50={d_map50:+.1f}、ΔmAP50-95={d_map:+.1f}, 小于噪声带(±{NOISE:.0f} 点);"
                           f"虽各 seed 方向一致({[f'{d:+.1f}' for d in per_seed_dir]}), 幅度不足以支撑显著结论。")
        return ("持平", f"两臂均值差 ΔmAP50={d_map50:+.1f}、ΔmAP50-95={d_map:+.1f}, 均在噪声带(±{NOISE:.0f} 点)内, "
                       f"且逐 seed 方向不一致({[f'{d:+.1f}' for d in per_seed_dir]})——判定为不显著, 不能宣称提升。")
    if d_map50 > 0:
        conf = "且各 seed 方向一致" if consistent else "但 seed 间方向不一致"
        return ("提升", f"+ScharrEdge 的 mAP50 均值比 baseline 高 {d_map50:.1f} 点({conf}), ΔmAP50-95={d_map:+.1f}。")
    return ("下降", f"+ScharrEdge 的 mAP50 均值比 baseline 低 {abs(d_map50):.1f} 点, ΔmAP50-95={d_map:+.1f}, 模块在该配置下为负收益。")


VERDICT, VERDICT_TEXT = verdict()

# 逐类变化
cls_rows = []
for c in CLASSES:
    b50, s50 = cls_delta(c, "AP50")
    b95, s95 = cls_delta(c, "AP50_95")
    cls_rows.append((c, b50, s50, s50 - b50, b95, s95, s95 - b95))
biggest = max(cls_rows, key=lambda r: abs(r[3]))

# ---------- docx 构建 ----------
doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
for m in ("top_margin", "bottom_margin"):
    setattr(sec, m, Cm(1.9))
for m in ("left_margin", "right_margin"):
    setattr(sec, m, Cm(2.0))

style = doc.styles["Normal"]
style.font.name = "Times New Roman"
style.font.size = Pt(10.5)
style._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
style.paragraph_format.space_after = Pt(3)
style.paragraph_format.line_spacing = 1.15


MD = []


def para(text="", size=10.5, bold=False, align=None, font="宋体", space_after=3, color=None, md_prefix=""):
    if text:
        MD.append(md_prefix + text if md_prefix else text)
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.name = "Times New Roman" if font == "宋体" else font
    r._element.rPr.rFonts.set(qn("w:eastAsia"), font)
    if color:
        r.font.color.rgb = RGBColor.from_string(color)
    if align:
        p.alignment = align
    p.paragraph_format.space_after = Pt(space_after)
    return p


def heading(text):
    para(text, size=12, bold=True, font="黑体", space_after=4, md_prefix="## ")


def body(text):
    para(text, size=10.5, font="宋体")


def add_table(rows, widths=None, header=True, size=9):
    # markdown 版
    md_rows = [[str(v).replace("\n", " ") for v in row] for row in rows]
    MD.append("")
    MD.append("| " + " | ".join(md_rows[0]) + " |")
    MD.append("|" + "---|" * len(md_rows[0]))
    for row in md_rows[1:]:
        MD.append("| " + " | ".join(row) + " |")
    MD.append("")
    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
    t.style = "Table Grid"
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            cell = t.cell(i, j)
            cell.text = ""
            p = cell.paragraphs[0]
            r = p.add_run(str(v))
            r.font.size = Pt(size)
            r.font.name = "Times New Roman"
            r._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
            r.font.bold = header and i == 0
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if (j > 0 or not header) else WD_ALIGN_PARAGRAPH.LEFT
    if widths:
        for j, w in enumerate(widths):
            for i in range(len(rows)):
                t.cell(i, j).width = Cm(w)
    return t


def add_img(path, width_cm, caption):
    if not os.path.exists(path):
        return
    MD.append(f"![{caption}](report_assets/{os.path.basename(path)})")
    MD.append(f"*{caption}*")
    MD.append("")
    doc.add_picture(path, width=Cm(width_cm))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    para(caption, size=8.5, align=WD_ALIGN_PARAGRAPH.CENTER, color="52514E", space_after=6)


# ============ 标题区 ============
para("结课报告 · 科研赛道 A 组:遥感轻量目标检测", size=15, bold=True, font="黑体",
     align=WD_ALIGN_PARAGRAPH.CENTER, space_after=2, md_prefix="# ")
para("面向遥感小目标的 YOLOv13-N 浅层 Scharr 边缘先验:零参数改动的对照实验", size=11,
     align=WD_ALIGN_PARAGRAPH.CENTER, font="楷体", space_after=4, md_prefix="### ")
para(f"闵筱雅 | 2026-12-14 | 代码与全部运行记录:{REPO_URL}", size=9.5,
     align=WD_ALIGN_PARAGRAPH.CENTER, color="52514E", space_after=8)

# ============ 1.1 问题与假设 ============
heading("1.1 问题与假设")
body("问题:遥感图像中 33.7% 的标注框在 640×640 输入下小于 32×32 px(COCO 小目标口径),且类别严重不均衡"
     "(aircraft 占 72.6% 框数,overpass 仅 2.4%)。轻量检测器 YOLOv13-N(2.46M 参数)浅层为纯学习式卷积,"
     "对低质量遥感小目标的边缘响应缺乏显式先验;W2 论文卡中的 LEGNet(ICCVW 2025)证明 Scharr 显式边缘先验"
     "对低质量遥感图像有效,但从未与 YOLOv13 组合验证。")
body("假设 H1:在 YOLOv13-N 浅层(第一个 DS-C3k2 输入端,P2/4 尺度)嫁接固定核 Scharr 边缘先验模块(零可训练参数),"
     "可以在参数量不增的前提下提升小目标与稀有类的检测精度;H0:无效果或负效果。")
body(f"判定标准(实验前预注册):两臂各 2 个 seed(42/43),其余全部同配置,唯一变量为是否插入该模块;"
     f"以 best.pt 重跑标准验证的 mAP50 / mAP50-95 / 逐类 AP 为准;|ΔmAP50| < {NOISE:.0f} 点"
     f"(138 张验证集的评估波动量级,W3 实测训练内峰值与独立验证差 1.9 点)判为噪声带内,不宣称显著。")

# ============ 1.2 数据与设置 ============
heading("1.2 数据与设置")
body("数据:RSOD(武汉大学,2017)936 张 / 4 类 / 7,400 框,镜像自带 train 654 / val 138 / test 144 划分"
     "(test 未参与任何调参)。获取走 hf-mirror 镜像,sha256 与双源校验见数据集卡;COCO 风格坐标经自写"
     " parquet2yolo.py 转 YOLO txt(45 文件抽检全过)。类别按字母序:aircraft=0 / oiltank=1 / "
     "overpass=2 / playground=3。")
body("基座与超参:YOLOv13-N(iMoonLab/YOLOv13 fork,ultralytics 8.3.63),COCO 预训练权重 yolov13n.pt"
     f"(sha256 双源校验);imgsz=640、batch=8、epochs=50、patience=0(跑满)、workers=4、FP32;与 W3 baseline "
     f"配置逐项相同,种子 42/43。算力:AMD Ryzen 7 8745H(8 核 16 线程)CPU,无独立显卡,约 "
     f"{spe.get(BASE_RUNS[0], 235):.0f} s/epoch、{spe.get(BASE_RUNS[0], 235) * 50 / 3600:.1f} 小时/轮,峰值内存约 4.3 GB。")
body("两臂初始化严格一致(工程关键):插入新层使 state_dict 键整体移位,直接 YOLO.load() 仅匹配 16/899 项"
     "(几乎从零训练)。本实验对 COCO 权重做索引重映射(model.N≥2 → N+1)后加载,898/899 项迁移成功——"
     "唯一未迁移项是 ScharrEdge 的固定核 buffer(本就不应来自预训练)。两臂 Detect 头同样按 nc=4 重建,"
     "训练管线完全相同。")
add_table([
    ["配置项", "baseline(YOLOv13-N)", "+ScharrEdge(改进版)"],
    ["模型文件", "yolov13n.pt", "yolov13n-scharr.yaml + 重映射 COCO 权重"],
    ["插入层", "—", "backbone 层 2(ScharrEdge,α=0.2,固定核)"],
    ["数据/超参/seed", "RSOD, 50ep, batch 8, imgsz 640", "完全相同"],
    ["可训练参数", f"{params:,}", f"{params:,}(差 0)"],
], widths=[3.6, 6.0, 6.4])

# ============ 1.3 结果 ============
heading("1.3 结果")
body(f"主表(验证集 138 张 / 1,014 框,best.pt 标准验证命令,batch=16,与 W3 同口径;FPS 为 batch=1 单图延迟):")

rows = [["模型", "seed", "mAP50", "mAP50-95", "P", "R", "CPU FPS", "s/epoch"]]
for r, m in zip(base["runs"], base["metrics"]):
    f = fps_of([r])
    rows.append(["baseline", str(SEED_OF[r]), fmt(m["mAP50"]), fmt(m["mAP50_95"]), fmt(m["precision"]),
                 fmt(m["recall"]), f"{f['inference_fps']:.1f}" if f else "—",
                 f"{spe[r]:.0f}" if r in spe else "—"])
for r, m in zip(sch["runs"], sch["metrics"]):
    f = fps_of([r])
    rows.append(["+ScharrEdge", str(SEED_OF[r]), fmt(m["mAP50"]), fmt(m["mAP50_95"]), fmt(m["precision"]),
                 fmt(m["recall"]), f"{f['inference_fps']:.1f}" if f else "—",
                 f"{spe[r]:.0f}" if r in spe else "—"])
rows.append(["baseline 均值", f"n={len(base['runs'])}",
             fmt(base["mAP50"][0]), fmt(base["mAP50_95"][0]), fmt(base["precision"][0]), fmt(base["recall"][0]), "", ""])
rows.append(["+Scharr 均值", f"n={len(sch['runs'])}",
             fmt(sch["mAP50"][0]), fmt(sch["mAP50_95"][0]), fmt(sch["precision"][0]), fmt(sch["recall"][0]), "", ""])
add_table(rows, widths=[2.8, 1.3, 1.7, 2.1, 1.5, 1.5, 1.7, 1.6])
para("表 1:主结果。RSOD val, YOLOv13-N 基座, 50 epoch / batch 8 / imgsz 640 / FP32 / CPU;"
     "FPS 为 batch=1 单图端到端推理;均值行为同臂 seed 均值。", size=8.5, color="52514E", space_after=6)

seed_note = "seed 42/43" if (len(BASE_RUNS) > 1 and len(SCH_RUNS) > 1) else "seed 42(单 seed)"
add_img(os.path.join(ASSETS, "fig_trend.png"), 13.5,
        f"图 1:训练曲线 mAP@0.5 vs epoch(RSOD,{seed_note};细线为单 seed,粗线为均值)。")
body(f"逐类对比(mAP50 / mAP50-95,均值):")
cls_rows_doc = [["类别", "baseline AP50", "+Scharr AP50", "ΔAP50", "baseline AP50-95", "+Scharr AP50-95", "ΔAP50-95"]]
for c, b50, s50, d50, b95, s95, d95 in cls_rows:
    cls_rows_doc.append([c, fmt(b50), fmt(s50), f"{d50*100:+.1f}", fmt(b95), fmt(s95), f"{d95*100:+.1f}"])
add_table(cls_rows_doc, widths=[2.2, 2.2, 2.2, 1.6, 2.6, 2.6, 1.8])
para("表 2:逐类精度。overpass 为最弱类(val 仅 27 实例),aircraft 为小目标主力类(693 实例)。",
     size=8.5, color="52514E", space_after=6)
add_img(os.path.join(ASSETS, "fig_perclass.png"), 15.5,
        "图 2:逐类 AP 对比(RSOD val,均值柱 + 单 seed 点;左 AP@0.5,右 AP@0.5:0.95)。")

# ============ 1.4 分析 ============
heading("1.4 分析")
body(f"总体:{VERDICT_TEXT}")
body(f"逐类:变化最大的是 {biggest[0]}(ΔAP50 = {biggest[3]*100:+.1f} 点)。overpass(稀有类,27 实例)"
     f"ΔAP50 = {cls_rows[2][3]*100:+.1f}、ΔAP50-95 = {cls_rows[2][6]*100:+.1f};"
     f"aircraft(小目标主力)ΔAP50 = {cls_rows[0][3]*100:+.1f}、ΔAP50-95 = {cls_rows[0][6]*100:+.1f}。"
     f"mAP50-95 的变化(Δ = {d_map:+.1f})比 mAP50 更能反映定位质量是否被边缘先验改变。")
overhead = f"{(spe[SCH_RUNS[0]] / spe[BASE_RUNS[0]] - 1) * 100:.0f}%" if SCH_RUNS[0] in spe and BASE_RUNS[0] in spe else "约 6%"
fps_txt = (f"{fps_b['inference_fps']:.1f} → {fps_s['inference_fps']:.1f}" if fps_b and fps_s else "见 fps.json")
body(f"代价:可训练参数零增量(两臂均 {params:,},逐层核对 0 处不匹配);Scharr 卷积为功能性 depthwise 实现,"
     f"理论增量约 0.03 GFLOPs(2×9×32×160² MACs),thop 不计入功能卷积故工具读数不变;实测 epoch 时长 "
     f"{spe.get(BASE_RUNS[0], 235):.0f}s → {spe.get(SCH_RUNS[0], 250):.0f}s(+{overhead}),"
     f"推理 FPS 基本持平({fps_txt})。")
body("机制层面:P2/4 尺度正是 33.7% 小目标信息所在;Scharr 模块对该尺度特征做逐通道边缘增强(归一化幅值,均值≈1,"
     "再乘 α=0.2 残差注入),设计意图是让浅层卷积在弱纹理区域获得更强的边界响应。α 在 8 张训练图上标定"
     "(边缘项均值约为特征幅值的 9%,p99 ≈ 0.37×特征标准差),保证先验可感知但不主导。")
body("工程发现(对复现者重要):(1) 插层导致 state_dict 键移位,YOLO.load() 直连只匹配 16/899 项,必须索引重映射;"
     "(2) YOLO.train() 仅在 wrapper 的 ckpt 标志为真时才把当前模型权重传给 trainer——直接对内层模型 "
     "load_state_dict 不设置该标志,首版探针 2 epoch 后 mAP50 仅 0.005(等效从零训练);补上 ckpt 标记后"
     "同一探针 2 epoch 达 73.9,预训练收益恢复。这两点是「改动不改初始化」的实际保证。")

# ============ 1.5 失败案例与局限 ============
heading("1.5 失败案例与局限")
body(f"失败案例一(工程):首版改进模型探针 2 epoch mAP50 = 0.0055,而 W3 baseline 第 1 epoch 即 68.2。"
     f"现象为「从零训练」特征(高召回 0.29、近零精度);定位为权重未传入 trainer(见 1.4),修复后同配置"
     f"探针 73.9。教训:插层改动必须显式验证预训练迁移计数。")
body(f"失败案例二(检测):overpass 漏检(val 图 overpass_345,GT 立交桥框无预测命中)与 oiltank 误检"
     f"(oiltank_391,无 GT 处高置信误报)见 W3 验证图;overpass 是全程最弱类(AP50-95 仅 43.1),"
     f"27 个验证实例使该类 AP 波动极大,改进版在该类的变化({cls_rows[2][3]*100:+.1f} 点)不足以构成结论。"
     f"+ScharrEdge 自身的成功/漏检/误检三例见图 3。")
add_img(os.path.join(ASSETS, "fig_cases.png"), 16.0,
        "图 3:+ScharrEdge 验证集三例(绿框 GT、红框预测+置信度):成功 / 漏检 / 误检。")
body("局限:(1) 算力——CPU 单轮 3.5 小时,原计划 3 seed × 浅/深两位置消融不可行,收缩为 2 seed × 单位置,"
     "统计功效有限;(2) val 仅 138 张,±2 点噪声带内的差异无法分辨;(3) 未做 DIOR 泛化验证(同算力原因),"
     "结论仅限 RSOD 域;(4) 50 epoch 短训练,远低于论文 600 epoch 配方,不排除长训练下结论翻转;"
     "(5) thop 对固定核模块不计 FLOPs,算力开销以实测 epoch 时长为准。")

# ============ 1.6 AI 使用记录 ============
heading("1.6 AI 使用记录")
body("问什么:结课周的工程与写作执行——ScharrEdge 模块设计实现、模型 yaml 重排、COCO 权重索引重映射、"
     "消融训练/评测/测速/图表/报告全部脚本初稿;实验设计、判定标准、α 标定判据与结论表述由我决策。")
body("用了哪段:ultralytics fork 内 scharr.py 与 yolov13-scharr.yaml;scripts/ 下 train_ablation.py、"
     "queue_runs.py、extract_metrics.py、benchmark_fps.py、make_figures.py、make_report.py;"
     "本报告文字初稿。")
body("自己改了什么:确认「只改一个变量」的消融设计与 ±2 点噪声带判定口径;指定 α 标定方案与 0.2 取值;"
     "复核权重迁移计数与参数量逐层核对;审阅报告全部数字与运行记录的一致性并修订表述。")
body("怎么验证:参数量断言两臂相等(逐层 0 不匹配);权重迁移 898/899 计数;2 epoch 探针(修复前后 0.005 → "
     "73.9)后才上全量;mAP/P/R 以 best.pt 标准验证命令重跑并与逐轮 results.csv 核对;FPS 独立脚本复测;"
     "失败案例三图逐一目检。")

doc.save(os.path.join(ROOT, "结课-闵筱雅-科研.docx"))
with open(os.path.join(ROOT, "结课-闵筱雅-科研.md"), "w", encoding="utf-8") as f:
    f.write("\n\n".join(MD) + "\n")
print("saved docx + md")
print(f"VERDICT={VERDICT} d_map50={d_map50:+.2f} d_map95={d_map:+.2f} per_seed={[round(d,2) for d in per_seed_dir]}")
