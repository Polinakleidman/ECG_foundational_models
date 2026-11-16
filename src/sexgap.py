"""Error analysis of the CODE-15% sex gap (harm6, trained on PTB-XL, evaluated on the 10 s CODE-15% test fold).
Questions: which labels carry the gap, is it prevalence (positives per sex), is it age (gap within age bins),
and is it the *source* (same test fold, models trained on CODE-15% itself).
  python src/sexgap.py  -> prints markdown tables, writes outputs/sexgap.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path("/home/polina.kleidman/ecg-fm-ood")
sys.path.insert(0, str(ROOT / "src"))
from analysis import load_run, test_metadata, PROC  # noqa: E402

MODELS = ["ecg_founder", "ecg_jepa_multiblock", "cpc", "s4", "net1d"]
NAME = {"ecg_founder": "ECGFounder", "ecg_jepa_multiblock": "ECG-JEPA", "cpc": "ECG-CPC", "s4": "S4", "net1d": "Net-1D"}


def auc(y, p):
    return roc_auc_score(y, p) if 0 < y.sum() < len(y) else np.nan


def macro(y, p, mask):
    return float(np.nanmean([auc(y[mask, j], p[mask, j]) for j in range(y.shape[1])]))


def runs(kind):
    out = []
    for m in MODELS:
        for s in range(3):
            d = (ROOT / "outputs/xdomain/finetuning_linear" / f"{m}_harm6_ptbxl__harm6_code15_s{s}") if kind == "ptbxl" \
                else (ROOT / "outputs/finetuning_linear" / f"{m}_harm6_code15_s{s}")
            if d.exists() and list(d.glob("predictions/*/agg/*.npz")):
                out.append((m, s, d))
    return out


def main():
    meta = test_metadata(ROOT / "data/proc" / PROC["code15"], "code15")
    rows = []
    for kind in ["ptbxl", "code15"]:
        for m, s, d in runs(kind):
            p, y, labels = load_run(d)
            assert len(y) == len(meta), (len(y), len(meta))
            f, mm = (meta.sex == "female").values, (meta.sex == "male").values
            r = {"source": kind, "model": NAME[m], "seed": s, "n_f": int(f.sum()), "n_m": int(mm.sum()),
                 "macro_f": macro(y, p, f), "macro_m": macro(y, p, mm)}
            for j, l in enumerate(labels):
                r[f"{l}_f"] = auc(y[f, j], p[f, j]); r[f"{l}_m"] = auc(y[mm, j], p[mm, j])
                r[f"{l}_posf"] = int(y[f, j].sum()); r[f"{l}_posm"] = int(y[mm, j].sum())
            for b in ["<40", "40-60", "60-80", ">80"]:
                ab = (meta.age_bin == b).values
                r[f"gap_{b}"] = macro(y, p, f & ab) - macro(y, p, mm & ab) if (f & ab).sum() >= 50 and (mm & ab).sum() >= 50 else np.nan
            rows.append(r)
    df = pd.DataFrame(rows); df.to_csv(ROOT / "outputs/sexgap.csv", index=False)
    labels = [c[:-2] for c in df.columns if c.endswith("_f") and c not in ("macro_f", "n_f")]
    print("test fold: female", int(df.n_f.iloc[0]), "male", int(df.n_m.iloc[0]), "| mean age f/m:",
          round(meta.age[meta.sex == "female"].mean(), 1), round(meta.age[meta.sex == "male"].mean(), 1))
    print("positives per label (female / male):", {l: (int(df[f"{l}_posf"].iloc[0]), int(df[f"{l}_posm"].iloc[0])) for l in labels})
    for kind in ["ptbxl", "code15"]:
        d = df[df.source == kind]
        print(f"\n### trained on {kind}: female - male AUROC, mean over seeds (n seeds)\n")
        print("| Model | macro gap | " + " | ".join(labels) + " | gap <40 | 40-60 | 60-80 | >80 |")
        print("|---|---|" + "---|" * len(labels) + "---|---|---|---|")
        for m in MODELS:
            x = d[d.model == NAME[m]]
            if not len(x):
                continue
            g = lambda c1, c2: (x[c1] - x[c2]).mean()
            cells = [f"{g('macro_f', 'macro_m'):+.3f} ({len(x)})"] + [f"{g(f'{l}_f', f'{l}_m'):+.3f}" for l in labels] + \
                    [f"{x[f'gap_{b}'].mean():+.3f}" for b in ["<40", "40-60", "60-80", ">80"]]
            print(f"| {NAME[m]} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
