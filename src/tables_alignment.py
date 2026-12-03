"""Markdown tables for the input-alignment section of notes/results.md, straight from a results CSV.

  python src/tables_alignment.py notes/results_<date>.csv            # print
  python src/tables_alignment.py notes/results_<date>.csv notes/results.md   # replace the block between the markers
  python src/tables_alignment.py --stats notes/analysis_<date>.csv [notes/results.md]   # CI / ECE / subgroup table, raw vs aligned

Cells are means over the available repetitions; a superscript-like suffix "(n)" is added when a cell has fewer runs
than the maximum of its row, "–" when there is none.
"""
import sys

import pandas as pd

M = ["s4", "net1d", "cpc", "ecg_founder", "ecg_jepa_multiblock", "ecg_fm"]
HEAD = "| S4 | Net-1D | ECG-CPC | ECGFounder | ECG-JEPA | ECG-FM |\n|---|---|---|---|---|---|---|"
START, END = "<!-- alignment-tables:start -->", "<!-- alignment-tables:end -->"


def table(f, title, rows, col="macro_auroc"):
    out = [f"| {title} " + HEAD]
    for label, tr, ev in rows:
        cells, ns = [], []
        for m in M:
            r = f[(f.train == tr) & (f["eval"] == ev) & (f.model == m)][col]
            cells.append(r.mean() if len(r) else None); ns.append(len(r))
        if not any(ns):
            continue
        nmax = max(ns)
        txt = ["–" if c is None else f"{c:.3f}" + (f" ({n})" if n < nmax else "") for c, n in zip(cells, ns)]
        out.append(f"| {label} [{nmax}] | " + " | ".join(txt) + " |")
    return "\n".join(out)


def build(csv):
    d = pd.read_csv(csv)
    f = d[(d["mode"] == "finetuning_linear") & (d.ratio.astype(float) == 100)]
    P, C = "harm6_ptbxl", "harm6_code15"
    blocks = []
    blocks.append("**A. Trained on PTB-XL, CODE-15% 10 s fold (n = 1361).** Number of runs per row in brackets.\n\n" + table(f, "Input", [
        ("raw (benchmark protocol)", P, C),
        ("`x0.5`: constant gain", P, C + "@x0.5"),
        ("`gain`: scalar from the dataset std ratio", P, C + "@gain"),
        ("`match`: dataset-level per-lead mean and std", P, C + "@match"),
        ("`center`: per-crop offset removal", P, C + "@center"),
        ("`center+x0.5`", P, C + "@center+x0.5"),
        ("`zs`: per-crop z-score", P, C + "@zs"),
        ("*trained on CODE-15% (in distribution)*", C, C)]))
    blocks.append("**B. Other sources and all record lengths, raw → `center+x0.5`.**\n\n" + table(f, "Source → target", [
        ("SPH → CODE-15% 10 s, raw", "harm6_sph", C), ("SPH → CODE-15% 10 s, aligned", "harm6_sph", C + "@center+x0.5"),
        ("Chapman → CODE-15% 10 s, raw", "harm6_chapman", C), ("Chapman → CODE-15% 10 s, aligned", "harm6_chapman", C + "@center+x0.5"),
        ("PTB-XL → CODE-15% all lengths (n = 3451), raw", P, "harm6_code15all"),
        ("PTB-XL → CODE-15% all lengths, aligned", P, "harm6_code15all@center+x0.5")]))
    T = "harm6_code_testall"
    blocks.append("**C. CODE-test (cardiologist labels; n = 826, ECG-JEPA 287).**\n\n" + table(f, "Source, input", [
        ("PTB-XL, 10 s records only (n = 287), raw", P, "harm6_code_test"),
        ("CODE-15%, 10 s records only, raw", C, "harm6_code_test"),
        ("PTB-XL, all records, raw", P, T), ("PTB-XL, `x0.5`", P, T + "@x0.5"), ("PTB-XL, `match`", P, T + "@match"), ("PTB-XL, `zs`", P, T + "@zs"),
        ("SPH, raw", "harm6_sph", T), ("Chapman, raw", "harm6_chapman", T),
        ("CODE-15%, raw", C, T), ("CODE-15%, `zs`", C, T + "@zs")]))
    blocks.append("**D. Controls: alignment where no mismatch exists (trained on PTB-XL).**\n\n" + table(f, "Target, input", [
        ("PTB-XL test fold, raw", P, P), ("PTB-XL test fold, `center`", P, P + "@center"), ("PTB-XL test fold, `zs`", P, P + "@zs"),
        ("Georgia, raw", P, "harm6_georgia"), ("Georgia, `match`", P, "harm6_georgia@match")]))
    return "\n\n".join(blocks)


NAME = {"s4": "S4", "net1d": "Net-1D", "cpc": "ECG-CPC", "ecg_founder": "ECGFounder", "ecg_jepa_multiblock": "ECG-JEPA", "ecg_fm": "ECG-FM"}
S_START, S_END = "<!-- shift-stats:start -->", "<!-- shift-stats:end -->"


def stats(csv):
    """Level statistics per model from an analysis CSV (src/collect_analysis.py): macro-AUROC and macro-AUPRC with the
    95 % bootstrap interval (per-run bounds averaged over the runs), macro ECE, female - male AUROC, AUROC of patients > 80."""
    a = pd.read_csv(csv)
    f = a[(a["mode"] == "finetuning_linear") & (a.ratio.astype(float) == 100)]
    P, C = "harm6_ptbxl", "harm6_code15"
    cells = [("PTB-XL test fold (in distribution)", P, P), ("CODE-15% 10 s fold, raw input", P, C), ("CODE-15% 10 s fold, `center+x0.5`", P, C + "@center+x0.5"),
             ("CODE-15% 10 s fold, model trained on CODE-15% (reference)", C, C)]
    out = []
    for title, tr, ev in cells:
        out.append(f"**{title}**\n\n| Model | runs | macro-AUROC [95 % CI] | macro-AUPRC [95 % CI] | macro ECE | female − male | AUROC, age > 80 |\n|---|---|---|---|---|---|---|")
        for m in M:
            r = f[(f.train == tr) & (f["eval"] == ev) & (f.model == m)]
            if r.empty:
                continue
            g = r.mean(numeric_only=True)
            gap = g["auroc[sex=female]"] - g["auroc[sex=male]"]
            out.append(f"| {NAME[m]} | {len(r)} | {g.macro_auroc:.3f} [{g.ci_lo:.3f}, {g.ci_hi:.3f}] | {g.macro_auprc:.3f} [{g.auprc_lo:.3f}, {g.auprc_hi:.3f}] | "
                       f"{g.macro_ece:.3f} | {gap:+.3f} | {g['auroc[age_bin=>80]']:.3f} |")
        out.append("")
    return "\n".join(out).rstrip()


def replace(path, start, end, txt):
    s = open(path).read()
    a, b = s.index(start) + len(start), s.index(end)
    open(path, "w").write(s[:a] + "\n" + txt + "\n" + s[b:])
    print("updated", path)


if __name__ == "__main__":
    if sys.argv[1] == "--stats":  # python src/tables_alignment.py --stats notes/analysis_<date>.csv [notes/results.md]
        txt = stats(sys.argv[2])
        replace(sys.argv[3], S_START, S_END, txt) if len(sys.argv) > 3 else print(txt)
    else:
        txt = build(sys.argv[1])
        replace(sys.argv[2], START, END, txt) if len(sys.argv) > 2 else print(txt)
