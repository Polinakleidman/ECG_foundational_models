"""Tables of the final report, computed from the CSV snapshots (no hand-copied numbers).

  python src/report_tables.py notes/results_<date>.csv notes/analysis_<date>.csv            # print every table (markdown)
  python src/report_tables.py notes/results_<date>.csv notes/analysis_<date>.csv report/report.src.md report/report.md
        -> copies the source and replaces each line `<!-- table:NAME -->` by the table NAME

Cells are means over the available repetitions; the number of runs is appended as "(n)" when it differs from the row's mode.
"""
import sys
from collections import Counter

import pandas as pd

M6 = ["s4", "net1d", "cpc", "ecg_founder", "ecg_jepa_multiblock", "ecg_fm"]
NAME = {"s4": "S4", "net1d": "Net-1D", "cpc": "ECG-CPC", "ecg_founder": "ECGFounder", "ecg_jepa_multiblock": "ECG-JEPA", "ecg_fm": "ECG-FM"}
# Al-Masud et al., Table 4 (fine-tuning, macro-AUROC)
PAPER = {
    "ptbxl_all": dict(ecg_founder=.934, ecg_jepa_multiblock=.940, ecg_fm=.927, cpc=.949, s4=.941, net1d=.929),
    "ptbxl_super": dict(ecg_founder=.935, ecg_jepa_multiblock=.921, ecg_fm=.916, cpc=.934, s4=.932, net1d=.924),
    "ptbxl_sub": dict(ecg_founder=.943, ecg_jepa_multiblock=.935, ecg_fm=.932, cpc=.940, s4=.938, net1d=.926),
    "chapman": dict(ecg_founder=.968, ecg_jepa_multiblock=.972, ecg_fm=.956, cpc=.962, s4=.963, net1d=.953),
    "sph": dict(ecg_founder=.983, ecg_jepa_multiblock=.980, ecg_fm=.966, cpc=.981, s4=.981, net1d=.967),
    "georgia": dict(ecg_founder=.920, ecg_jepa_multiblock=.918, ecg_fm=.912, cpc=.913, s4=.903, net1d=.884),
    "cpsc2018": dict(ecg_founder=.966, ecg_jepa_multiblock=.974, ecg_fm=.972, cpc=.969, s4=.962, net1d=.949),
    "cpsc_extra": dict(ecg_founder=.906, ecg_jepa_multiblock=.897, ecg_fm=.862, cpc=.898, s4=.852, net1d=.818),
    "ningbo": dict(ecg_founder=.974, ecg_jepa_multiblock=.973, ecg_fm=.971, cpc=.973, s4=.972, net1d=.968),
}
DS = {"ptbxl_all": "PTB-XL, all 71 statements", "ptbxl_super": "PTB-XL, 5 superclasses", "ptbxl_sub": "PTB-XL, subclasses", "chapman": "Chapman", "sph": "SPH",
      "georgia": "Georgia", "cpsc2018": "CPSC2018", "cpsc_extra": "CPSC-Extra", "ningbo": "Ningbo"}
TARGETS = [("harm6_ptbxl", "PTB-XL (in dist.)"), ("harm6_code15", "CODE-15% 10 s"), ("harm6_code_testall", "CODE-test"), ("harm6_sph", "SPH"), ("harm6_chapman", "Chapman"),
           ("harm6_ningbo", "Ningbo"), ("harm6_georgia", "Georgia"), ("harm6_cpsc2018", "CPSC2018"), ("harm6_cpsc_extra", "CPSC-Extra")]


def load(path):
    r = pd.read_csv(path)
    r["target"] = r["eval"].fillna(r["train"])
    r["full"] = r.ratio.isna() | (r.ratio == 100)
    return r


def cell(x, digits=3, mode_n=None, sd=False):
    if len(x) == 0:
        return "–"
    s = f"{x.mean():.{digits}f}"
    if sd and len(x) > 1:
        s += f" ± {x.std(ddof=1):.3f}"
    if mode_n is not None and len(x) != mode_n:
        s += f" ({len(x)})"
    return s


def row_cells(sel, models, **kw):
    xs = [sel[sel.model == m].macro_auroc for m in models]
    ns = [len(x) for x in xs if len(x)]
    mode_n = Counter(ns).most_common(1)[0][0] if ns else None
    return [cell(x, mode_n=mode_n, **kw) for x in xs], mode_n


def md(header, rows):
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(r) + " |" for r in rows])


def t_reproduction(r, a=None):
    ft = r[(r.kind == "train") & (r["mode"] == "finetuning_linear") & r.full]
    rows, n_cells, n_ok, worst = [], 0, 0, []
    for ds, label in DS.items():
        out = [label]
        for m in M6:
            x = ft[(ft.train == ds) & (ft.model == m)].macro_auroc
            p = PAPER[ds][m]
            if len(x) == 0:
                out.append(f"– / {p:.3f}"); continue
            d = x.mean() - p; n_cells += 1; ok = abs(round(d, 3)) <= 0.010; n_ok += ok
            if not ok:
                worst.append(f"{NAME[m]} on {label} {d:+.3f}")
            out.append(f"{x.mean():.3f} / {p:.3f}" + (f" ({len(x)})" if len(x) > 1 else "") + ("" if ok else " \\*"))
        rows.append(out)
    note = f"{n_cells} cells, {n_ok} within ±0.010 of the paper; outside (marked \\*): " + "; ".join(worst) + "."
    return md(["Dataset (ours / paper)"] + [NAME[m] for m in M6], rows), note


def t_frozen(r, a=None):
    fz = r[(r.kind == "train") & (r["mode"] == "frozen") & (r.train == "ptbxl_all")]
    paper = dict(ecg_founder=.927, ecg_jepa_multiblock=.934, ecg_fm=.884, cpc=.931, s4=.941, net1d=.929)
    return md(["", *[NAME[m] for m in M6]], [["ours"] + [cell(fz[fz.model == m].macro_auroc) for m in M6], ["paper"] + [f"{paper[m]:.3f}" for m in M6]])


def t_xdomain(r, a=None, train="harm6_ptbxl"):
    x = r[(r.train == train) & (r["mode"] == "finetuning_linear") & r.full]
    rows = []
    for t, label in TARGETS:
        if t == train:
            sel = x[(x.kind == "train")]
        else:
            sel = x[(x.kind == "xdomain") & (x["eval"] == t)]
        if t == "harm6_code_testall":
            sel = sel[(sel.model != "ecg_jepa_multiblock")]  # ECG-JEPA is scored on the 287 ten-second records only
        cells, mode_n = row_cells(sel, M6)
        if t == "harm6_code_testall":
            j = x[(x["eval"] == t) & (x.model == "ecg_jepa_multiblock")].macro_auroc
            cells[M6.index("ecg_jepa_multiblock")] = (f"{j.mean():.3f} ‡" if len(j) else "–")
        n = int(sel.n_test.max()) if len(sel) else 0
        rows.append([f"{label} (n = {n:,})"] + cells)
    return md(["Target"] + [NAME[m] for m in M6], rows)


def t_sources(r, a=None):
    """CODE-15% 10 s fold from every source, raw and aligned, plus the in-distribution reference."""
    x = r[(r["mode"] == "finetuning_linear") & r.full]
    rows = []
    for src, label in [("harm6_ptbxl", "PTB-XL"), ("harm6_sph", "SPH"), ("harm6_chapman", "Chapman")]:
        for ev, lab2 in [("harm6_code15", "raw"), ("harm6_code15@center+x0.5", "aligned")]:
            cells, mode_n = row_cells(x[(x.train == src) & (x["eval"] == ev)], M6)
            rows.append([f"{label}, {lab2} [{mode_n}]"] + cells)
    cells, mode_n = row_cells(x[(x.train == "harm6_code15") & (x.kind == "train")], M6)
    rows.append([f"CODE-15% (in distribution) [{mode_n}]"] + cells)
    return md(["Training source, input"] + [NAME[m] for m in M6], rows)


def t_alignment(r, a=None):
    x = r[(r.train == "harm6_ptbxl") & (r["mode"] == "finetuning_linear") & r.full]
    spec = [("harm6_code15", "raw (benchmark protocol)"), ("harm6_code15@x0.5", "amplitude × 0.5"), ("harm6_code15@match", "dataset-level mean and std matched"),
            ("harm6_code15@center", "per-crop mean removed"), ("harm6_code15@center+x0.5", "per-crop mean removed, × 0.5"), ("harm6_code15@zs", "per-crop z-score")]
    rows = []
    for ev, label in spec:
        cells, mode_n = row_cells(x[x["eval"] == ev], M6)
        rows.append([f"{label} [{mode_n}]"] + cells)
    y = r[(r.train == "harm6_code15") & (r.kind == "train") & (r["mode"] == "finetuning_linear") & r.full]
    cells, mode_n = row_cells(y, M6)
    rows.append([f"*trained on CODE-15%* [{mode_n}]"] + cells)
    return md(["Input to the PTB-XL-trained model"] + [NAME[m] for m in M6], rows)


def t_codetest(r, a=None):
    x = r[(r["mode"] == "finetuning_linear") & r.full]
    spec = [("harm6_ptbxl", "harm6_code_test", "PTB-XL, 10 s records only, raw"), ("harm6_code15", "harm6_code_test", "CODE-15%, 10 s records only, raw"),
            ("harm6_ptbxl", "harm6_code_testall", "PTB-XL, all records, raw"), ("harm6_ptbxl", "harm6_code_testall@zs", "PTB-XL, all records, per-crop z-score"),
            ("harm6_code15", "harm6_code_testall", "CODE-15%, all records, raw")]
    rows = []
    for tr, ev, label in spec:
        cells, mode_n = row_cells(x[(x.train == tr) & (x["eval"] == ev)], M6)
        rows.append([f"{label} [{mode_n}]"] + cells)
    return md(["Training source, records, input"] + [NAME[m] for m in M6], rows)


def t_controls(r, a=None):
    x = r[(r.train == "harm6_ptbxl") & (r["mode"] == "finetuning_linear") & r.full]
    rows = []
    for ev, label in [(None, "PTB-XL test fold, raw"), ("harm6_ptbxl@center", "PTB-XL test fold, per-crop mean removed"), ("harm6_ptbxl@zs", "PTB-XL test fold, per-crop z-score"),
                      ("harm6_georgia", "Georgia, raw"), ("harm6_georgia@match", "Georgia, dataset-level matching")]:
        sel = x[x.kind == "train"] if ev is None else x[x["eval"] == ev]
        cells, mode_n = row_cells(sel, M6)
        rows.append([f"{label} [{mode_n}]"] + cells)
    return md(["Target, input"] + [NAME[m] for m in M6], rows)


def t_acs(r, a=None):
    x = r[(r.train == "acs_chongqing") & (r.kind == "train") & (r["mode"] == "finetuning_linear") & r.full]
    rows = []
    for m in sorted(M6, key=lambda m: -x[x.model == m].macro_auroc.mean() if (x.model == m).any() else 0):
        s = x[x.model == m]
        if len(s) == 0:
            continue
        runs = ", ".join(f"{v:.3f}" for v in s.sort_values("seed").macro_auroc)
        rows.append([NAME[m], f"{s.macro_auroc.mean():.3f}", runs, f"{s.macro_auprc.mean():.3f}"])
    return md(["Model", "macro-AUROC", "single runs", "macro-AUPRC"], rows)


def t_labeleff(r, a=None):
    x = r[(r.train == "harm6_ptbxl") & (r["mode"] == "finetuning_linear")]
    out = []
    for ev, label in [(None, "PTB-XL, in distribution"), ("harm6_code15", "CODE-15% 10 s fold, raw input"), ("harm6_code15@center+x0.5", "CODE-15% 10 s fold, aligned input")]:
        sel = x[x.kind == "train"] if ev is None else x[x["eval"] == ev]
        rows = []
        for m in M6:
            s = sel[sel.model == m]
            cells = []
            for ratio in (1, 5, 10, 25, 100):
                v = s[s.full].macro_auroc if ratio == 100 else s[s.ratio == ratio].macro_auroc
                cells.append(cell(v))
            rows.append([NAME[m]] + cells)
        out.append(f"**{label}**\n\n" + md(["Model", "1 % (174)", "5 % (871)", "10 % (1,742)", "25 % (4,355)", "100 % (17,418)"], rows))
    return "\n\n".join(out)


def t_frozen_shift(r, a=None):
    x = r[(r.train == "harm6_ptbxl") & r.full]
    rows = []
    for mode in ("finetuning_linear", "frozen"):
        for ev, label in [(None, "PTB-XL"), ("harm6_code15", "CODE-15%, raw"), ("harm6_code15@center+x0.5", "CODE-15%, aligned"), ("harm6_code_testall", "CODE-test"), ("harm6_georgia", "Georgia"), ("harm6_sph", "SPH")]:
            sel = x[(x["mode"] == mode) & (x.kind == "train")] if ev is None else x[(x["mode"] == mode) & (x["eval"] == ev)]
            if ev == "harm6_code_testall":
                sel = sel[sel.n_test > 500]
            cells, mode_n = row_cells(sel, M6)
            rows.append([f"{'fine-tuned' if mode == 'finetuning_linear' else 'frozen'}: {label} [{mode_n}]"] + cells)
    return md(["Encoder: target"] + [NAME[m] for m in M6], rows)


def t_stats(r, a):
    if a is None:
        return "(analysis CSV not given)"
    a = a.copy(); a["full"] = a.ratio.isna() | (a.ratio == 100)
    x = a[(a.train == "harm6_ptbxl") & (a["mode"] == "finetuning_linear") & a.full]
    out = []
    for ev, label in [(None, "PTB-XL test fold (in distribution)"), ("harm6_code15", "CODE-15% 10 s fold, raw input"), ("harm6_code15@center+x0.5", "CODE-15% 10 s fold, aligned input")]:
        sel = x[x.kind == "train"] if ev is None else x[x["eval"] == ev]
        rows = []
        for m in M6:
            s = sel[sel.model == m]
            if len(s) == 0:
                continue
            gap = (s["auroc[sex=female]"] - s["auroc[sex=male]"]).mean()
            rows.append([NAME[m], str(len(s)), f"{s.macro_auroc.mean():.3f} [{s.ci_lo.mean():.3f}, {s.ci_hi.mean():.3f}]",
                         f"{s.macro_auprc.mean():.3f} [{s.auprc_lo.mean():.3f}, {s.auprc_hi.mean():.3f}]", f"{s.macro_ece.mean():.3f}", f"{gap:+.3f}", f"{s['auroc[age_bin=>80]'].mean():.3f}"])
        out.append(f"**{label}**\n\n" + md(["Model", "runs", "macro-AUROC [95 % CI]", "macro-AUPRC [95 % CI]", "macro ECE", "female − male", "AUROC, age > 80"], rows))
    return "\n\n".join(out)


TABLES = {"reproduction": lambda r, a=None: t_reproduction(r)[0], "reproduction_note": lambda r, a=None: t_reproduction(r)[1], "frozen": t_frozen, "xdomain": t_xdomain, "sources": t_sources, "alignment": t_alignment, "codetest": t_codetest,
          "controls": t_controls, "acs": t_acs, "labeleff": t_labeleff, "frozen_shift": t_frozen_shift, "stats": t_stats}

if __name__ == "__main__":
    r = load(sys.argv[1]); a = pd.read_csv(sys.argv[2]) if len(sys.argv) > 2 else None
    if len(sys.argv) > 4:
        src = open(sys.argv[3]).read()
        for name, fn in TABLES.items():
            tag = f"<!-- table:{name} -->"
            if tag in src:
                src = src.replace(tag, fn(r, a))
        open(sys.argv[4], "w").write(src)
    else:
        for name, fn in TABLES.items():
            print(f"\n## {name}\n\n{fn(r, a)}")
