"""Figures for the presentation: the same data as src/figures.py, drawn for a 1920 x 1080 slide (large type, no titles,
background of the deck). 1 inch = 100 slide pixels, saved at 200 dpi.

python src/slide_figures.py results.csv analysis.csv figures/slides/ [notes/example_records.npz]
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from figures import C, NAME, ORDER

BG, INK, SOFT, RULE = "#F7F5F0", "#14213D", "#46506A", "#DAD5C8"
plt.rcParams.update({"font.size": 19, "font.family": ["Inter", "Helvetica Neue", "Arial", "DejaVu Sans"], "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": RULE, "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#E6E1D6", "grid.linewidth": 1.0,
                     "axes.axisbelow": True, "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG, "text.color": INK,
                     "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT, "axes.linewidth": 1.2})
AL = "harm6_code15@center+x0.5"


def base(df):
    return df[(df["mode"] == "finetuning_linear") & (df.train == "harm6_ptbxl")]


def alignment(df, out):
    f = base(df); f = f[f.ratio.astype(float) == 100]
    conds = [("harm6_code15", "raw input\n(benchmark protocol)"), ("harm6_code15@match", "dataset-level\nmean and std matched"),
             ("harm6_code15@center", "mean of each lead\nremoved per crop"), (AL, "mean removed,\namplitude × 0.5")]
    ind = df[(df["mode"] == "finetuning_linear") & (df.ratio.astype(float) == 100) & (df.train == "harm6_code15") & (df["eval"] == "harm6_code15")]
    fig, ax = plt.subplots(figsize=(16.64, 6.4))
    lo, hi = ind.macro_auroc.min(), ind.macro_auroc.max()
    ax.axhspan(lo, hi, color="#E3DED2", lw=0, zorder=1)
    ax.text(1.5, hi + 0.006, f"band: the same architectures trained on CODE-15% itself ({lo:.2f}–{hi:.2f})", fontsize=17, color=SOFT, va="bottom", ha="center")
    left = []
    for m in ORDER:
        ys = []
        for j, (ev, _) in enumerate(conds):
            v = f[(f.model == m) & (f["eval"] == ev)].macro_auroc
            ys.append(v.mean() if len(v) else np.nan)
        xs = [j for j, y in enumerate(ys) if not np.isnan(y)]
        if not xs:
            continue
        ax.plot(xs, [ys[j] for j in xs], color=C[m], lw=4, marker="o", ms=15, mec=BG, mew=2.5, zorder=3)
        left.append((ys[0], NAME[m]))
    y_prev = -1.0
    for y, name in sorted(left):
        yl = max(y, y_prev + 0.027); y_prev = yl
        ax.text(-0.1, yl, f"{name}  {y:.2f}", ha="right", va="center", fontsize=19, color=INK)
    last = [f[(f.model == m) & (f["eval"] == AL)].macro_auroc.mean() for m in ORDER]
    last = [v for v in last if not np.isnan(v)]
    ax.text(len(conds) - 1 + 0.1, (min(last) + max(last)) / 2, f"all {len(last)} models\n{min(last):.2f}–{max(last):.2f}", ha="left", va="center", fontsize=19, color=INK, fontweight="bold")
    ax.set_xticks(range(len(conds))); ax.set_xticklabels([c[1] for c in conds], color=INK)
    ax.set_xlim(-0.82, len(conds) - 1 + 0.62); ax.set_ylim(0.66, 1.008); ax.set_ylabel("macro-AUROC, CODE-15% 10 s test fold")
    ax.tick_params(length=0, pad=10)
    fig.tight_layout(pad=0.4); fig.savefig(out / "alignment.png", dpi=200); plt.close(fig); print("written", out / "alignment.png")


def label_efficiency(df, out):
    x = base(df)
    has_al = ((x["eval"] == AL) & (x.ratio.astype(float) < 100)).any()
    panels = [("harm6_ptbxl", "PTB-XL test fold (same dataset)"), ("harm6_code15", "CODE-15%, raw input")] + ([(AL, "CODE-15%, offset removed")] if has_al else [])
    fig, axes = plt.subplots(1, len(panels), figsize=(16.64, 5.9), sharey=True)
    for k, (ax, (ev, title)) in enumerate(zip(axes, panels)):
        t = x[x["eval"] == ev].groupby(["model", "ratio"]).macro_auroc.mean()
        for m in ORDER:
            if m not in t.index.get_level_values(0):
                continue
            ser = t.loc[m].sort_index()
            if len(ser) < 2:
                continue
            ax.plot(ser.index, ser.values, "-o", color=C[m], lw=3.5, ms=11, mec=BG, mew=2, label=NAME[m])
        ax.set_xscale("log"); ax.set_xticks([1, 5, 10, 25, 100]); ax.set_xticklabels(["1 %", "5 %", "10 %", "25 %", "100 %"]); ax.minorticks_off()
        ax.set_title(title, fontsize=20, loc="left", color=INK, pad=14, fontweight="bold"); ax.set_ylim(0.5, 1.0); ax.tick_params(length=0, pad=8)
        ax.set_xlabel("share of PTB-XL training labels")
    axes[0].set_ylabel("macro-AUROC")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, ncol=len(l), fontsize=19, loc="lower center", bbox_to_anchor=(0.5, -0.01), handlelength=1.4, columnspacing=1.8)
    fig.tight_layout(rect=(0, 0.09, 1, 1), pad=0.4, w_pad=1.6); fig.savefig(out / "label_efficiency.png", dpi=200); plt.close(fig); print("written", out / "label_efficiency.png")


def calibration(an, out):
    d = an[(an.train == "harm6_ptbxl") & (an["mode"] == "finetuning_linear") & (an.ratio.astype(float) == 100)]
    cells = [("PTB-XL\n(same dataset)", "harm6_ptbxl"), ("CODE-15%\nraw input", "harm6_code15"), ("CODE-15%\noffset removed", AL)]
    fig, axes = plt.subplots(1, 2, figsize=(16.64, 5.6))
    n = len(ORDER); w = 0.8 / n
    for ax, key, ylab, lim, thr, fmt in [(axes[0], "ece", "expected calibration error", (0, 0.092), 0.05, "{:.3f}"),
                                         (axes[1], "gap", "AUROC, women − men", (-0.02, 0.115), 0.09, "{:+.2f}")]:
        for i, m in enumerate(ORDER):
            vals = []
            for _, ev in cells:
                g = d[(d["eval"] == ev) & (d.model == m)].mean(numeric_only=True)
                vals.append(g["macro_ece"] if key == "ece" else g["auroc[sex=female]"] - g["auroc[sex=male]"])
            xs = np.arange(len(cells)) + (i - (n - 1) / 2) * w
            ax.bar(xs, vals, w * 0.86, color=C[m], label=NAME[m], lw=0)
            for xx, v in zip(xs, vals):
                if v >= thr:   # label only the bars the slide talks about
                    ax.text(xx, v + lim[1] * 0.012, fmt.format(v), ha="center", va="bottom", fontsize=16, color=INK)
        ax.set_xticks(range(len(cells))); ax.set_xticklabels([c[0] for c in cells], color=INK); ax.set_ylim(*lim)
        ax.set_title(ylab, fontsize=20, loc="left", color=INK, pad=14, fontweight="bold"); ax.tick_params(length=0, pad=8)
    axes[1].axhline(0, color=RULE, lw=1.2)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, ncol=len(l), fontsize=19, loc="lower center", bbox_to_anchor=(0.5, -0.01), handlelength=1.2, columnspacing=1.8)
    fig.tight_layout(rect=(0, 0.1, 1, 1), pad=0.4, w_pad=2.5); fig.savefig(out / "calibration.png", dpi=200); plt.close(fig); print("written", out / "calibration.png")


def offset_example(npz, out, bg=None):
    """Lead II of one typical test record per group (src/example_records.py: the record with the median baseline offset),
    four seconds from the middle of the record, in mV exactly as the models receive it."""
    d = np.load(npz)
    panels = [("ptbxl", "PTB-XL (Germany)", "#1D5FA8"), ("code15_7s", "CODE-15%, 7-second export", "#1D5FA8"), ("code15_10s", "CODE-15%, 10-second export", "#C2410C")]
    fig, axes = plt.subplots(1, 3, figsize=(16.64, 4.6), sharey=True)
    if bg:  # the report uses a white page, the slides the deck background
        fig.patch.set_facecolor(bg)
    for ax, (k, title, col) in zip(axes, panels):
        if bg:
            ax.set_facecolor(bg)
        x = d[k][:, 1]; fs = int(d[k + "_fs"]); a = len(x) // 2 - 2 * fs; seg = x[a:a + 4 * fs]; t = np.arange(len(seg)) / fs
        ax.axhline(0, color=SOFT, lw=1.6, ls=(0, (5, 4)), zorder=1)
        ax.plot(t, seg, color=col, lw=2.6, zorder=3)
        m = float(x.mean())
        if abs(m) > 0.3:  # mark the baseline of the record and its distance from zero
            ax.axhline(m, color=col, lw=1.6, ls=(0, (2, 3)), zorder=2)
            ax.annotate("", xy=(0.1, m), xytext=(0.1, 0), arrowprops=dict(arrowstyle="<->", color=INK, lw=2))
            ax.text(0.03, 0.95, f"baseline at {m:+.1f} mV".replace("-", "−"), transform=ax.transAxes, ha="left", va="top", fontsize=19, color=INK, fontweight="bold", zorder=4)
        ax.set_title(title, fontsize=20, loc="left", color=INK, pad=14, fontweight="bold")
        ax.set_xlim(0, 4); ax.set_xticks([0, 1, 2, 3, 4]); ax.set_xlabel("seconds"); ax.tick_params(length=0, pad=8)
    axes[0].set_ylabel("lead II, mV")
    fig.tight_layout(pad=0.4, w_pad=1.6); fig.savefig(out / "offset_example.png", dpi=200, facecolor=bg or BG); plt.close(fig); print("written", out / "offset_example.png")


if __name__ == "__main__":
    df = pd.read_csv(sys.argv[1]); an = pd.read_csv(sys.argv[2]); out = Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
    alignment(df, out); label_efficiency(df, out); calibration(an, out)
    if len(sys.argv) > 4:
        offset_example(sys.argv[4], out)
        offset_example(sys.argv[4], out.parent, bg="white")  # figures/offset_example.png for the report
