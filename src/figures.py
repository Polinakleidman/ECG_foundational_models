"""Bar charts for notes/results.md from outputs/results.csv (run locally or on the cluster).

python src/figures.py results.csv figures/ [analysis.csv [reliability.csv]]
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# categorical palette (fixed order, validated for CVD): blue, orange, aqua, yellow, magenta
C = {"s4": "#2a78d6", "ecg_founder": "#eb6834", "ecg_jepa_multiblock": "#1baf7a", "net1d": "#eda100", "cpc": "#e87ba4", "ecg_fm": "#6250d6", "paper": "#c3c2b7"}
NAME = {"s4": "S4", "ecg_founder": "ECGFounder", "ecg_jepa_multiblock": "ECG-JEPA", "net1d": "Net-1D", "cpc": "ECG-CPC", "ecg_fm": "ECG-FM"}
ORDER = ["s4", "ecg_founder", "ecg_jepa_multiblock", "net1d", "cpc", "ecg_fm"]
PAPER = {("ptbxl_all", "s4"): .941, ("ptbxl_all", "ecg_founder"): .934, ("ptbxl_all", "ecg_jepa_multiblock"): .940, ("ptbxl_all", "net1d"): .929, ("ptbxl_all", "cpc"): .949,
         ("ptbxl_super", "s4"): .932, ("ptbxl_super", "ecg_founder"): .935, ("ptbxl_super", "ecg_jepa_multiblock"): .921, ("ptbxl_super", "net1d"): .924, ("ptbxl_super", "cpc"): .934,
         ("ptbxl_all", "ecg_fm"): .927, ("ptbxl_super", "ecg_fm"): .916}

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c3c2b7",
                     "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#e8e7e2", "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "text.color": "#0b0b0b", "axes.labelcolor": "#52514e",
                     "xtick.color": "#52514e", "ytick.color": "#52514e"})


def style_bar(bars):
    for b in bars:
        b.set_linewidth(0)


def grouped(ax, groups, series, values, width=0.18, ylim=(0.5, 1.0), fmt="{:.3f}", ylabel="macro-AUROC (test)", rot=0, lfs=7.5, err=None, label_floor=None):
    """groups: x categories; series: list of (key, label, color); values[(group, key)] -> float or None; err[(group, key)] -> (lo, hi) whiskers;
    label_floor[(group, key)] -> the value label is placed above this height (used when a reference marker sits above the bar)."""
    xs = range(len(groups))
    n = len(series)
    if n * (width + 0.02) > 0.9:  # six models: shrink the bars (and the value labels) so that a group still fits its slot
        width = 0.9 / n - 0.02; lfs = min(lfs, 6.5)
    for i, (key, label, color) in enumerate(series):
        off = (i - (n - 1) / 2) * (width + 0.02)
        vals = [values.get((g, key)) for g in groups]
        bars = ax.bar([x + off for x in xs], [v if v is not None else 0 for v in vals], width, color=color, label=label)
        style_bar(bars)
        for b, v, g in zip(bars, vals, groups):
            if v is not None:
                top = v
                if err and (g, key) in err:
                    lo, hi = err[(g, key)]
                    ax.errorbar(b.get_x() + b.get_width() / 2, v, yerr=[[v - lo], [hi - v]], fmt="none", ecolor="#52514e", elinewidth=0.8, capsize=2)
                    top = hi
                if label_floor and label_floor.get((g, key)) is not None:
                    top = max(top, label_floor[(g, key)])
                ax.text(b.get_x() + b.get_width() / 2, top + 0.004, fmt.format(v), ha="center", va="bottom", fontsize=lfs, color="#52514e", rotation=rot)
    ax.set_xticks(list(xs)); ax.set_xticklabels(groups)
    ax.set_ylim(*ylim); ax.set_ylabel(ylabel)


def legend_below(ax, ncol):
    ax.legend(frameon=False, ncol=ncol, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.16), handlelength=1.2, columnspacing=1.4)


# paper Table 4 (finetuning, macro-AUROC): dataset -> (ECGFounder, ECG-JEPA, ECG-FM, ECG-CPC, S4, Net1D)
TABLE4 = {"PTB-XL all": (.934, .940, .927, .949, .941, .929), "PTB-XL super": (.935, .921, .916, .934, .932, .924),
          "PTB-XL sub": (.943, .935, .932, .940, .938, .926), "CODE-15%": (.987, .991, .986, .989, .990, .983),
          "Chapman": (.968, .972, .956, .962, .963, .953), "SPH": (.983, .980, .966, .981, .981, .967),
          "Georgia": (.920, .918, .912, .913, .903, .884), "CPSC2018": (.966, .974, .972, .969, .962, .949),
          "CPSC-Extra": (.906, .897, .862, .898, .852, .818), "Ningbo": (.974, .973, .971, .973, .972, .968)}
T4_MODELS = ["ecg_founder", "ecg_jepa_multiblock", "ecg_fm", "cpc", "s4", "net1d"]


def paper_table4(out):
    groups = list(TABLE4)
    vals = {(g, m): TABLE4[g][i] for g in groups for i, m in enumerate(T4_MODELS)}
    fig, ax = plt.subplots(figsize=(12, 4.4))
    grouped(ax, groups, [(m, NAME[m], C[m]) for m in T4_MODELS], vals, width=0.12, ylim=(0.8, 1.02), fmt="{:.3f}", rot=90, lfs=6)
    legend_below(ax, 6)
    ax.set_title("Paper, Table 4: fine-tuning macro-AUROC per dataset (reference values we reproduce)", loc="left", fontsize=10.5, pad=10)
    fig.tight_layout(); fig.savefig(out / "paper_table4.png", dpi=160); plt.close(fig)


def main(csv, out):
    df = pd.read_csv(csv); df.loc[df["mode"] == "bad_ost", "mode"] = "finetuning_linear"; out = Path(out); out.mkdir(exist_ok=True)
    tr = df[(df.kind == "train") & (df["mode"] == "finetuning_linear") & (df.seed == 0)]
    val = {(r.train, r.model): r.macro_auroc for r in tr.itertuples()}

    # 1. reproduction vs paper
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    groups = ["ptbxl_all", "ptbxl_super"]
    models = [m for m in ORDER if any((g, m) in val for g in groups)]
    series = []
    for m in models:
        series.append((m, NAME[m] + " (ours)", C[m]))
    vals = {}
    for g in groups:
        for m in models:
            vals[(g, m)] = val.get((g, m))
    # paper values as hollow markers
    grouped(ax, groups, series, vals, width=0.16, ylim=(0.85, 0.97), label_floor={k: PAPER.get(k) for k in vals})
    n = len(series)
    w = 0.16 if n * 0.18 <= 0.9 else 0.9 / n - 0.02  # same bar width as grouped()
    for gi, g in enumerate(groups):
        for i, m in enumerate(models):
            off = (i - (n - 1) / 2) * (w + 0.02)
            if vals.get((g, m)) is not None:
                ax.plot(gi + off, PAPER[(g, m)], marker="_", ms=14 if n <= 5 else 11, mew=2, color="#0b0b0b", ls="none")
    ax.plot([], [], marker="_", ms=12, mew=2, color="#0b0b0b", ls="none", label="paper (Table 4)")
    legend_below(ax, 4 if n > 5 else 5)
    ax.set_xticklabels(["PTB-XL all (71 labels)", "PTB-XL super (5 labels)"])
    ax.set_title("Reproduction: fine-tuning on PTB-XL, ours vs paper", loc="left", fontsize=11)
    fig.tight_layout(); fig.savefig(out / "reproduction_ptbxl.png", dpi=160); plt.close(fig)

    # 2. cross-domain harm6
    # mean over independent repetitions (full label budget), whiskers = min-max over repetitions
    rat = df["ratio"].astype(float) if "ratio" in df else pd.Series(100.0, index=df.index)
    h6 = df[(df.train == "harm6_ptbxl") & (df["mode"] == "finetuning_linear") & (rat == 100)]
    evals = ["harm6_ptbxl"] + [e for e in ["harm6_code15", "harm6_sph", "harm6_chapman", "harm6_cpsc2018", "harm6_cpsc_extra", "harm6_georgia", "harm6_ningbo"] if (h6["eval"] == e).any()]
    vals, err = {}, {}
    for (e, m), g in h6.groupby(["eval", "model"]).macro_auroc:
        vals[(e, m)] = g.mean(); err[(e, m)] = (g.min(), g.max())
    models = [m for m in ORDER if any(vals.get((e, m)) for e in evals)]
    lab = {"harm6_ptbxl": "PTB-XL\n(Germany)", "harm6_code15": "CODE-15%\n(Brazil)", "harm6_sph": "SPH\n(China)", "harm6_chapman": "Chapman\n(China)",
           "harm6_cpsc2018": "CPSC2018\n(China)", "harm6_cpsc_extra": "CPSC-Extra\n(China)", "harm6_georgia": "Georgia\n(USA)", "harm6_ningbo": "Ningbo\n(China)"}
    fig, ax = plt.subplots(figsize=(max(6, (1.6 if len(models) <= 5 else 2.3) * len(evals) + 2), 4.2))
    grouped(ax, evals, [(m, NAME[m], C[m]) for m in models], vals, width=0.18, ylim=(0.5, 1.02), err=err)
    legend_below(ax, len(models))
    ax.set_xticklabels([("PTB-XL\n(in-distribution)" if e == "harm6_ptbxl" else lab.get(e, e)) for e in evals])
    nrep = int(h6.groupby(["eval", "model"]).size().max())
    ax.set_title(f"Cross-domain transfer: trained on PTB-XL (Germany), 6 shared labels, no re-training (mean of {nrep} runs, whiskers = range)", loc="left", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "xdomain_harm6.png", dpi=160); plt.close(fig)

    # 2b. reverse transfer: trained on CODE-15%
    rv = df[(df.train == "harm6_code15") & (df["mode"] == "finetuning_linear") & (rat == 100)]
    if len(rv):
        evals = ["harm6_code15"] + [e for e in ["harm6_ptbxl", "harm6_sph", "harm6_chapman", "harm6_cpsc2018", "harm6_cpsc_extra", "harm6_georgia", "harm6_ningbo"] if (rv["eval"] == e).any()]
        vals = {(e, m): g.mean() for (e, m), g in rv.groupby(["eval", "model"]).macro_auroc}
        models = [m for m in ORDER if any(vals.get((e, m)) for e in evals)]
        fig, ax = plt.subplots(figsize=(max(6, 1.6 * len(evals) + 2), 4.2))
        grouped(ax, evals, [(m, NAME[m], C[m]) for m in models], vals, width=0.18, ylim=(0.5, 1.02))
        legend_below(ax, 5)
        ax.set_xticklabels([("CODE-15%\n(in-distribution)" if e == "harm6_code15" else lab.get(e, e)) for e in evals])
        ax.set_title("Reverse transfer: trained on CODE-15% (Brazil; 10 of 98 folds, 50 epochs), same 6 labels, no re-training", loc="left", fontsize=10)
        fig.tight_layout(); fig.savefig(out / "xdomain_reverse.png", dpi=160); plt.close(fig)

    # 2c. source matrix: which training domain transfers best (one run per cell; PTB-XL / CODE-15% rows = mean over repetitions)
    src = ["harm6_ptbxl", "harm6_code15", "harm6_sph", "harm6_chapman"]
    tg = ["harm6_ptbxl", "harm6_code15", "harm6_sph", "harm6_chapman", "harm6_cpsc2018", "harm6_cpsc_extra", "harm6_georgia", "harm6_ningbo"]
    sm = df[df.train.isin(src) & df["eval"].isin(tg) & (df["mode"] == "finetuning_linear") & (rat == 100)]
    if sm.train.nunique() >= 3:
        short = {"harm6_ptbxl": "PTB-XL", "harm6_code15": "CODE-15%", "harm6_sph": "SPH", "harm6_chapman": "Chapman", "harm6_cpsc2018": "CPSC2018",
                 "harm6_cpsc_extra": "CPSC-Extra", "harm6_georgia": "Georgia", "harm6_ningbo": "Ningbo"}
        srcs = [s for s in src if (sm.train == s).any()]
        models = [m for m in ORDER if (sm.model == m).any()]
        mean = sm.groupby(["model", "train", "eval"]).macro_auroc.mean()
        fig, axes = plt.subplots(1, len(models), figsize=(3.0 * len(models) + 1.2, 3.4), sharey=True)
        for ax, m in zip(axes, models):
            mat = np.full((len(srcs), len(tg)), np.nan)
            for i, s_ in enumerate(srcs):
                for j, e in enumerate(tg):
                    mat[i, j] = mean.get((m, s_, e), np.nan)
            ax.imshow(mat, cmap="Blues", vmin=0.6, vmax=1.0, aspect="auto")
            for i in range(len(srcs)):
                for j in range(len(tg)):
                    v = mat[i, j]
                    if np.isfinite(v):
                        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color=("white" if v > 0.9 else "#0b0b0b"),
                                fontweight=("bold" if srcs[i] == tg[j] else "normal"))
            ax.set_xticks(range(len(tg))); ax.set_xticklabels([short[e] for e in tg], rotation=90, fontsize=7)
            ax.set_yticks(range(len(srcs))); ax.set_yticklabels([short[s_] for s_ in srcs], fontsize=8)
            ax.set_title(NAME[m], fontsize=10); ax.tick_params(length=0)
            for sp in ax.spines.values(): sp.set_visible(False)
        axes[0].set_ylabel("trained on")
        fig.suptitle("Macro-AUROC by training source (rows) and evaluation target (columns); bold = in distribution", x=0.01, ha="left", fontsize=10)
        fig.tight_layout(); fig.savefig(out / "source_matrix.png", dpi=160); plt.close(fig)

    # 3. Chongqing ACS per label
    acs = tr[tr.train == "acs_chongqing"]
    if len(acs):
        labels = ["STEMI", "NSTEMI", "UA", "OMI", "AMI", "CTO"]
        vals = {}
        for r in acs.itertuples():
            for tok in str(r.per_label).split():
                k, v = tok.split(":"); vals[(k, r.model)] = float(v)
            vals[("macro", r.model)] = r.macro_auroc
        models = [m for m in ORDER if ("macro", m) in vals]
        fig, ax = plt.subplots(figsize=(8.5 if len(models) <= 5 else 10.0, 4.4))
        grouped(ax, ["macro"] + labels, [(m, NAME[m], C[m]) for m in models], vals, width=0.18, ylim=(0.5, 1.0), fmt="{:.2f}", ylabel="AUROC (test)", rot=90, lfs=7)
        legend_below(ax, len(models))
        ax.set_xticklabels(["macro"] + labels)
        ax.set_title("Unseen task: acute coronary syndrome, Chongqing 2026 (patient-level split, n test = 946)", loc="left", fontsize=10.5)
        fig.tight_layout(); fig.savefig(out / "acs_chongqing.png", dpi=160); plt.close(fig)
    paper_table4(out)
    if "ratio" in df and (df["ratio"].astype(float) < 100).any():
        label_efficiency(df, out)
    alignment(df, out)
    print("figures written to", out)


def alignment(df, out):
    """PTB-XL-trained models on the CODE-15% 10 s fold under evaluation-time input alignment (src/input_tfm.py):
    raw input -> dataset-level statistics matching -> per-crop offset removal -> offset removal + amplitude x 0.5.
    Line = mean over seeds, faint dots = single runs,
    grey band = range of the same models trained on CODE-15% itself (in distribution)."""
    rat = df["ratio"].astype(float)
    f = df[(df["mode"] == "finetuning_linear") & (rat == 100) & (df.train == "harm6_ptbxl")]
    conds = [("harm6_code15", "raw input\n(benchmark protocol)"), ("harm6_code15@match", "dataset-level\nmean/std matching"),
             ("harm6_code15@center", "per-record\noffset removed"), ("harm6_code15@center+x0.5", "offset removed,\namplitude × 0.5")]
    if f[f["eval"] == conds[-1][0]].empty:
        return
    ind = df[(df["mode"] == "finetuning_linear") & (rat == 100) & (df.train == "harm6_code15") & (df["eval"] == "harm6_code15")]
    models = [m for m in ORDER if (f[f["eval"] == conds[-1][0]].model == m).any()]
    fig, ax = plt.subplots(figsize=(9.4, 4.9))
    if len(ind):
        lo, hi = ind.macro_auroc.min(), ind.macro_auroc.max()
        ax.axhspan(lo, hi, color="#e8e7e2", lw=0, zorder=1)
        ax.text(0.12, hi + 0.004, f"grey band: the same models trained on CODE-15% itself ({lo:.2f}–{hi:.2f})", fontsize=8.5, color="#52514e", va="bottom")
    left = []
    for m in models:
        ys = []
        for j, (ev, _) in enumerate(conds):
            v = f[(f.model == m) & (f["eval"] == ev)].macro_auroc
            if len(v) > 1:
                ax.scatter([j] * len(v), v, s=16, color=C[m], alpha=0.35, linewidths=0, zorder=2)
            ys.append(v.mean() if len(v) else np.nan)
        xs = [j for j, y in enumerate(ys) if not np.isnan(y)]  # a model may lack a condition: connect what exists
        ax.plot(xs, [ys[j] for j in xs], color=C[m], lw=2, marker="o", ms=8, mec="#fcfcfb", mew=1.5, label=NAME[m], zorder=3)
        left.append((ys[0], NAME[m]))
    # direct labels at the raw-input end, where the models are apart (nudged so that they never overlap)
    y_prev = -1.0
    for y, name in sorted(left):
        yl = max(y, y_prev + 0.022); y_prev = yl
        ax.text(-0.09, yl, f"{name}  {y:.2f}", ha="right", va="center", fontsize=9, color="#0b0b0b")
    last = [f[(f.model == m) & (f["eval"] == conds[-1][0])].macro_auroc.mean() for m in models]
    ax.text(len(conds) - 1 + 0.09, (min(last) + max(last)) / 2, f"all {len(models)} models\n{min(last):.2f}–{max(last):.2f}", ha="left", va="center", fontsize=9, color="#0b0b0b")
    ax.set_xticks(range(len(conds))); ax.set_xticklabels([c[1] for c in conds])
    ax.set_xlim(-0.75, len(conds) - 1 + 0.6); ax.set_ylim(0.65, 1.005); ax.set_ylabel("macro-AUROC, CODE-15% 10 s test fold")
    ax.set_title("Trained on PTB-XL, evaluated on CODE-15%: the gap is a baseline offset in the records\n"
                 "(weights unchanged, only the test records are transformed; line = mean over runs, dots = single runs)",
                 loc="left", fontsize=10)
    legend_below(ax, len(models))
    fig.tight_layout(); fig.savefig(out / "input_alignment.png", dpi=160); plt.close(fig)
    print("figure written:", out / "input_alignment.png")


def label_efficiency(df, out):
    """macro-AUROC vs share of PTB-XL training labels (harm6), in distribution and under shift; 100 % = mean over repetitions."""
    rat = df["ratio"].astype(float)
    x = df[(df.train == "harm6_ptbxl") & (df["mode"] == "finetuning_linear")]
    al = "harm6_code15@center+x0.5"
    has_aligned = ((x["eval"] == al) & (x["ratio"].astype(float) < 100)).any()  # reduced-label checkpoints re-evaluated on aligned input
    panels = [("harm6_ptbxl", "PTB-XL (in distribution)"), ("harm6_code15", "CODE-15% 10 s fold, raw input"),
              (al, "CODE-15% 10 s fold, offset removed, × 0.5") if has_aligned else ("harm6_georgia", "Georgia (USA)")]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 4.0), sharey=True)
    for ax, (ev, title) in zip(axes, panels):
        g = x[x["eval"] == ev].groupby(["model", "ratio"]).macro_auroc
        t, lo, hi, cnt = g.mean(), g.min(), g.max(), g.count()
        for m in ORDER:
            if m not in t.index.get_level_values(0):
                continue
            ser = t.loc[m].sort_index()
            ax.plot(ser.index, ser.values, "-o", color=C[m], lw=2, ms=6, label=NAME[m] + (" *" if m == "ecg_jepa_multiblock" and "code15" in ev else ""))
            rep = [r for r in ser.index if cnt.loc[(m, r)] > 1]  # min–max whiskers where a cell has several repetitions
            if rep:
                ax.vlines(rep, [lo.loc[(m, r)] for r in rep], [hi.loc[(m, r)] for r in rep], color=C[m], lw=1.2)
        ax.set_xscale("log"); ax.set_xticks([1, 5, 10, 25, 100]); ax.set_xticklabels(["1 %", "5 %", "10 %", "25 %", "100 %"])
        ax.set_xlabel("share of PTB-XL training labels"); ax.set_title(title, fontsize=10, loc="left")
        ax.set_ylim(0.5, 1.0); ax.grid(True, axis="x", color="#e8e7e2", lw=0.6)
        ax.legend(frameon=False, fontsize=8, loc="lower right")
    axes[0].set_ylabel("macro-AUROC (test)")
    fig.suptitle("Label efficiency: trained on a fraction of PTB-XL (six shared labels, 100 epochs), evaluated without re-training", x=0.01, ha="left", fontsize=10.5)
    fig.text(0.99, 0.01, "* ECG-JEPA was pretrained on CODE-15%", ha="right", fontsize=8, color="#52514e")
    fig.tight_layout(rect=(0, 0.03, 1, 0.95)); fig.savefig(out / "label_efficiency.png", dpi=160); plt.close(fig)
    print("figure written:", out / "label_efficiency.png")


def calibration(analysis_csv, out):
    """Macro ECE and female-minus-male AUROC gap of PTB-XL-trained models (harm6, mean over repetitions): in distribution,
    on the CODE-15% 10 s fold with raw input, and on the same fold with aligned input (offset removed, amplitude x 0.5)."""
    df = pd.read_csv(analysis_csv); out = Path(out)
    df = df[(df.train == "harm6_ptbxl") & (df["mode"] == "finetuning_linear") & (df.ratio.astype(float) == 100)]
    cells = [("PTB-XL\n(in distribution)", "harm6_ptbxl"), ("CODE-15%\nraw input", "harm6_code15"), ("CODE-15%\noffset removed, × 0.5", "harm6_code15@center+x0.5")]
    cells = [c for c in cells if (df["eval"] == c[1]).any()]
    groups = [c[0] for c in cells]
    ece, gap = {}, {}
    for g, ev in cells:
        d = df[df["eval"] == ev].groupby("model").mean(numeric_only=True)
        for m, r in d.iterrows():
            ece[(g, m)] = r["macro_ece"]
            gap[(g, m)] = r["auroc[sex=female]"] - r["auroc[sex=male]"]
    series = [(m, NAME[m] + (" *" if m == "ecg_jepa_multiblock" else ""), C[m]) for m in ORDER if (groups[0], m) in ece]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    grouped(axes[0], groups, series, ece, ylim=(0, 0.1), fmt="{:.3f}", ylabel="macro ECE (lower is better)")
    axes[0].set_title("Calibration", fontsize=10, loc="left")
    grouped(axes[1], groups, series, gap, ylim=(-0.02, 0.12), fmt="{:+.2f}", ylabel="AUROC female − male")
    axes[1].axhline(0, color="#c3c2b7", linewidth=0.8); axes[1].set_title("Sex gap", fontsize=10, loc="left")
    legend_below(axes[0], len(series))
    fig.text(0.99, 0.01, "* ECG-JEPA was pretrained on CODE-15%", ha="right", fontsize=7.5, color="#52514e")
    fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(out / "shift_calibration.png", dpi=160); plt.close(fig)
    print("figure written:", out / "shift_calibration.png")


def reliability(rel_csv, out):
    """Reliability diagrams (pooled over the six labels and the repetitions; 15 equal-width confidence bins, bins with
    fewer than 10 predictions per run dropped) for PTB-XL-trained models: in distribution, CODE-15% raw, CODE-15% aligned."""
    r = pd.read_csv(rel_csv)
    r = r[(r["mode"] == "finetuning_linear") & (r.ratio.astype(float) == 100) & (r.train == "harm6_ptbxl")]
    panels = [("harm6_ptbxl", "PTB-XL test fold (in distribution)"), ("harm6_code15", "CODE-15% 10 s fold, raw input"),
              ("harm6_code15@center+x0.5", "CODE-15% 10 s fold, offset removed, × 0.5")]
    panels = [p for p in panels if (r["eval"] == p[0]).any()]
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(4.3 * len(panels), 4.5), sharey=True)
    for ax, (ev, title) in zip(np.atleast_1d(axes), panels):
        ax.plot([0, 1], [0, 1], color="#c3c2b7", lw=1, ls=(0, (4, 3)), zorder=1)
        for m in ORDER:
            g = r[(r["eval"] == ev) & (r.model == m)]
            if g.empty:
                continue
            runs = g.seed.nunique()
            g = g.assign(cw=g.conf * g.n, aw=g.acc * g.n).groupby("bin")[["cw", "aw", "n"]].sum()
            g = g[g.n >= 10 * runs]
            ax.plot(g.cw / g.n, g.aw / g.n, color=C[m], lw=2, marker="o", ms=6, mec="#fcfcfb", mew=1.2, label=NAME[m], zorder=3)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal"); ax.grid(True, axis="x", color="#e8e7e2", lw=0.6)
        ax.set_xlabel("predicted probability"); ax.set_title(title, fontsize=10, loc="left")
    np.atleast_1d(axes)[0].set_ylabel("observed frequency of the label")
    h, l = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, ncol=len(l), fontsize=8.5, loc="lower center", bbox_to_anchor=(0.5, 0.0), handlelength=1.2, columnspacing=1.4)
    fig.suptitle("Calibration of PTB-XL-trained models: below the diagonal = over-confident", x=0.01, ha="left", fontsize=10.5)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95)); fig.savefig(out / "reliability.png", dpi=160); plt.close(fig)
    print("figure written:", out / "reliability.png")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
    if len(sys.argv) > 3:
        calibration(sys.argv[3], sys.argv[2])
    if len(sys.argv) > 4:
        reliability(sys.argv[4], Path(sys.argv[2]))
