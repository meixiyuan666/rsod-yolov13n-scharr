# -*- coding: utf-8 -*-
"""结课报告图表生成: 训练曲线图 + 逐类 AP 对比图。
数据来源: runs/detect/<run>/results.csv (逐轮 mAP50) 与 metrics.json (最终验证)。
已有多少 run 就画多少(可重复运行, 全部训练完成后重跑一次得到最终版)。

Usage: python -I make_figures.py
输出: report_assets/fig_trend.png, report_assets/fig_perclass.png
"""
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 9

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "report_assets")
os.makedirs(OUT, exist_ok=True)

# 参考调色板(dataviz): slot1 蓝 = baseline, slot2 橙 = +ScharrEdge
BASE, SCHARR = "#2a78d6", "#eb6834"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"

ARMS = {
    "base": {"runs": ["w3_full", "base_s43"], "color": BASE, "label": "baseline (YOLOv13-N)"},
    "scharr": {"runs": ["scharr_s42", "scharr_s43"], "color": SCHARR, "label": "+ScharrEdge (本文)"},
}


def has_csv(run):
    return os.path.exists(os.path.join(ROOT, "runs", "detect", run, "results.csv"))


def has_json(run):
    return os.path.exists(os.path.join(ROOT, "runs", "detect", run, "metrics.json"))


def style_ax(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelcolor=INK2)
    ax.grid(axis="y", color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)


# ---------- 图 1: 训练曲线 mAP50 vs epoch ----------
fig, ax = plt.subplots(figsize=(5.8, 3.4), dpi=200)
fig.patch.set_facecolor(SURFACE)
legend_handles = []
for arm, cfg in ARMS.items():
    curves = []
    for run in cfg["runs"]:
        path = os.path.join(ROOT, "runs", "detect", run, "results.csv")
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path)
        curves.append((df["epoch"], df["metrics/mAP50(B)"] * 100, run))
    if not curves:
        continue
    # 单 seed 细线(上下文)
    for ep, mp, run in curves:
        ax.plot(ep, mp, color=cfg["color"], linewidth=1.0, alpha=0.30)
    # 均值粗线
    if len(curves) > 1:
        n = min(len(c[1]) for c in curves)
        mean = sum(c[1].values[:n] for c in curves) / len(curves)
        ep0 = curves[0][0].values[:n]
    else:
        mean, ep0 = curves[0][1].values, curves[0][0].values
    h, = ax.plot(ep0, mean, color=cfg["color"], linewidth=2.2)
    legend_handles.append(h)
    # 线尾直接标注
    ax.annotate(cfg["label"], xy=(ep0[-1], mean[-1]), xytext=(4, 0),
                textcoords="offset points", color=INK2, fontsize=8.5, va="center")

ax.set_xlabel("epoch", color=INK2)
ax.set_ylabel("mAP@0.5 (%)", color=INK2)
ax.set_xlim(1, 52)
style_ax(ax)
ax.legend(legend_handles, [ARMS[a]["label"] for a in ARMS if any(has_csv(r) for r in ARMS[a]["runs"])],
          loc="lower right", frameon=False, fontsize=8.5, labelcolor=INK2)
fig.tight_layout()
p1 = os.path.join(OUT, "fig_trend.png")
fig.savefig(p1, facecolor=SURFACE)
print("saved", p1)

# ---------- 图 2: 逐类 AP50 / AP50-95 对比(均值条 + 单 seed 点) ----------
CLASSES = ["aircraft", "oiltank", "overpass", "playground"]
data = {}
for arm, cfg in ARMS.items():
    per_seed = []
    for run in cfg["runs"]:
        path = os.path.join(ROOT, "runs", "detect", run, "metrics.json")
        if not os.path.exists(path):
            continue
        with open(path, "r", encoding="utf-8") as f:
            per_seed.append(json.load(f)["per_class"])
    if per_seed:
        data[arm] = per_seed

if data:
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2), dpi=200, sharey=True)
    fig.patch.set_facecolor(SURFACE)
    for ax, (metric, title) in zip(axes, [("AP50", "AP@0.5 (%)"), ("AP50_95", "AP@0.5:0.95 (%)")]):
        xs = range(len(CLASSES))
        w = 0.34
        for k, (arm, cfg) in enumerate(ARMS.items()):
            if arm not in data:
                continue
            vals = [[pc[c][metric] * 100 for c in CLASSES] for pc in data[arm]]
            mean = [sum(v[i] for v in vals) / len(vals) for i in range(len(CLASSES))]
            pos = [x + (k - 0.5) * (w + 0.04) for x in xs]
            ax.bar(pos, mean, width=w, color=cfg["color"], label=cfg["label"], zorder=2)
            # 单 seed 散点(同一 hue, 深色描边)
            for v in vals:
                ax.scatter(pos, [v[i] for i in range(len(CLASSES))], s=14, color=cfg["color"],
                           edgecolors=SURFACE, linewidths=0.8, zorder=3)
            for x, mv in zip(pos, mean):
                ax.text(x, mv + 1.2, f"{mv:.1f}", ha="center", color=INK2, fontsize=7.2, zorder=4)
        ax.set_xticks(list(xs))
        ax.set_xticklabels(CLASSES, fontsize=8.5)
        ax.set_title(title, color=INK, fontsize=9.5)
        ax.set_ylim(0, 108)
        style_ax(ax)
    axes[0].set_ylabel("AP (%)", color=INK2)
    handles, labels = axes[0].get_legend_handles_labels()
    axes[1].legend(handles, labels, loc="lower left", frameon=False, fontsize=8.5, labelcolor=INK2)
    fig.tight_layout()
    p2 = os.path.join(OUT, "fig_perclass.png")
    fig.savefig(p2, facecolor=SURFACE)
    print("saved", p2)

print("done")
