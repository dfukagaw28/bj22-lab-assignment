"""原稿 5.4 節の図 3: student_count.py の結果から，得をできる学生の割合を学生数ごとに描く。

帯は市場を単位とした 95% 信頼区間。
出力: results/student_count.png
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

# 原稿と同じ和文フォント（TeX Live の原ノ味ゴシック）があれば使う
FONT_DIR = Path("/usr/share/texlive/texmf-dist/fonts/opentype/public/haranoaji")
for name in ["HaranoAjiGothic-Regular.otf", "HaranoAjiGothic-Medium.otf"]:
    if (FONT_DIR / name).exists():
        font_manager.fontManager.addfont(str(FONT_DIR / name))
        plt.rcParams["font.family"] = "Harano Aji Gothic"

# 人気の偏り α（順序のある量）を青の濃淡で表す
ALPHA_COLORS = {0.0: "#86b6ef", 0.1: "#3987e5", 0.2: "#1c5cab", 0.5: "#0d366b"}
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
PANELS = [("F", "(a) 規則 F"), ("L", "(b) 規則 L（下限）")]


def per_market(df):
    """学生数・α・市場ごとの，得をできる学生の割合（%）。"""
    gain = df.rank_truth > df.rank_best_dev
    return (100 * gain.groupby([df.n, df.alpha, df.market]).mean()).rename("manip_pct").reset_index()


def mean_ci(x):
    m = x.mean()
    h = 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0
    return pd.Series({"mean": m, "lo": m - h, "hi": m + h})


def place_labels(ax, items, min_gap_px=12):
    """右端の直接ラベルを，重ならないよう縦にずらして置く。items は (y, text)。"""
    ax.figure.canvas.draw()
    trans = ax.transData
    x_end = ax.get_xlim()[1]
    placed = []
    for py, y, t in sorted((trans.transform((0, y))[1], y, t) for y, t in items):
        if placed and py - placed[-1] < min_gap_px:
            py = placed[-1] + min_gap_px
        placed.append(py)
        y_disp = trans.inverted().transform((0, py))[1]
        ax.annotate(t, (x_end, y_disp), xytext=(-2, 0), textcoords="offset points",
                    ha="right", va="center", fontsize=8.5, color=INK2, annotation_clip=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, default=24)
    ap.add_argument("--out", default="results/student_count.png")
    args = ap.parse_args()

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.4), facecolor=SURFACE, sharey=True)
    for ax, (rule, title) in zip(axes, PANELS):
        pm = per_market(pd.read_csv(f"results/student_count_{rule}.csv"))
        ns = sorted(pm.n.unique())
        ax.set_facecolor(SURFACE)
        ends = []
        for alpha, color in ALPHA_COLORS.items():
            s = pm[pm.alpha == alpha].groupby("n").manip_pct.apply(mean_ci).unstack()
            s["lo"] = s.lo.clip(lower=0)
            ax.fill_between(s.index, s.lo, s.hi, color=color, alpha=0.18, linewidth=0)
            ax.plot(s.index, s["mean"], color=color, linewidth=1.8, marker="o", markersize=3.5,
                    markeredgecolor=SURFACE, markeredgewidth=0.8, label=f"α = {alpha:g}")
            ends.append((s["mean"].iloc[-1], f"α={alpha:g}"))
        ax.set_title(title, loc="left", fontsize=10.5, color=INK, pad=8)
        if ax is axes[0]:
            ax.set_ylabel("学生の割合（%）", fontsize=9, color=INK2)
        ax.set_xlim(ns[0] - 0.5, ns[-1] + 3.5)
        ticks = [n for n in ns if (n - ns[0]) % 4 == 0] + ([ns[-1]] if (ns[-1] - ns[0]) % 4 else [])
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{n}\n(+{n % args.m})" for n in ticks], fontsize=8.5, color=MUTED)
        ax.tick_params(axis="y", labelsize=8.5, colors=MUTED)
        ax.tick_params(length=0)
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ["top", "right", "left"]:
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(AXIS)
        ax.set_xlabel("学生数（括弧内は +1 の席数）", fontsize=9, color=INK2)
        ax._ends = ends

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, ["人気の偏り " + labels[0]] + labels[1:], loc="upper left", ncol=len(labels), frameon=False,
               fontsize=9, labelcolor=INK2, bbox_to_anchor=(0.005, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    for ax in axes:
        place_labels(ax, ax._ends)
    fig.savefig(args.out, dpi=150, facecolor=SURFACE)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
