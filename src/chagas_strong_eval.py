"""Confirmed-label Chagas (chagas_strong: SaMi-Trop positives vs 10 s CODE-15% self-reported negatives).
Per model: in-distribution test AUROC/AUPRC with bootstrap CI, AUROC within age bins and by sex (age confound check:
SaMi-Trop patients are older than CODE-15% negatives), sensitivity at 90 % specificity; transfer: specificity on PTB-XL
(German negatives) at the same threshold, AUROC on the CODE-15% self-reported test fold (all lengths and 10 s only).
  python src/chagas_strong_eval.py [MODE] [VARIANT] [REP] -> prints markdown, writes outputs/chagas_strong<VARIANT>.csv (VARIANT e.g. @center;
  use "" for none; REP = repetition index of the runs, default 0, other values add _s<REP> to the file name)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = Path("/home/polina.kleidman/ecg-fm-ood")
sys.path.insert(0, str(ROOT / "src"))
from analysis import load_run, test_metadata, threshold_at_specificity, sens_spec, bootstrap_ci, PROC  # noqa: E402

MODELS = ["ecg_founder", "ecg_jepa_multiblock", "ecg_fm", "cpc", "s4", "net1d"]
NAME = {"ecg_founder": "ECGFounder", "ecg_jepa_multiblock": "ECG-JEPA", "ecg_fm": "ECG-FM", "cpc": "ECG-CPC", "s4": "S4", "net1d": "Net-1D"}


def auc(y, p):
    return float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else np.nan


def main(mode="finetuning_linear", variant="", rep="0"):  # variant e.g. "@center": models trained and evaluated with that input transform
    meta = test_metadata(ROOT / "data/proc/chagas_strong", "strong")
    dfp = pd.read_pickle(ROOT / "data/proc/chagas_strong/df_memmap.pkl")
    te = dfp[dfp.strat_fold == dfp.strat_fold.max()]
    print(f"test fold n = {len(te)}, positives {int(te.chagas.sum())}; age median pos/neg: "
          f"{te.age[te.chagas == 1].median():.0f}/{te.age[te.chagas == 0].median():.0f}; female share pos/neg: "
          f"{(te.sex[te.chagas == 1] == 'female').mean():.2f}/{(te.sex[te.chagas == 0] == 'female').mean():.2f}")
    code = pd.read_pickle(ROOT / "data/proc/code15/df_memmap.pkl"); code = code[code.strat_fold >= 0]
    lab = pd.read_csv(ROOT / "data/labels/code15_chagas_labels.csv").set_index("exam_id")["chagas"]
    code = code[code["id_exam"].map(lab).notna()]  # same row filter as tasks.chagas_code15 (records with a Challenge label)
    code = code[(code.strat_fold == code.strat_fold.max()) & (code.data_length >= 1000)]
    rows = []
    for m in MODELS:
        d = ROOT / "outputs" / mode / f"{m}_chagas_strong{variant}_s{rep}"
        if not d.exists() or not list(d.glob("predictions/*/agg/*.npz")):
            continue
        p, y, _ = load_run(d); p, y = p[:, 0], y[:, 0]
        assert len(y) == len(meta) == len(te)
        r = {"model": NAME[m], "n": len(y), "pos": int(y.sum()), "auroc": auc(y, p),
             "auroc_ci": bootstrap_ci(lambda a, b: roc_auc_score(a, b), y[:, None], p[:, None], 200),
             "auprc": float(average_precision_score(y, p))}
        for b in ["<40", "40-60", "60-80", ">80"]:
            k = (meta.age_bin == b).values; r[f"auroc_age{b}"] = auc(y[k], p[k]) if y[k].sum() >= 10 and (1 - y[k]).sum() >= 10 else np.nan
            r[f"n_age{b}"] = f"{int(y[k].sum())}/{int((1 - y[k]).sum())}"
        for sx in ["female", "male"]:
            k = (meta.sex == sx).values; r[f"auroc_{sx}"] = auc(y[k], p[k])
        thr = threshold_at_specificity(y, p, 0.9); r["thr"] = float(thr)
        r["sens_at_spec90"], _ = sens_spec(y, p, thr)
        xd = ROOT / "outputs/xdomain" / mode
        e = xd / f"{m}_chagas_strong{variant}__chagas_ptbxl{variant}_s{rep}"
        if list(e.glob("predictions/*/agg/*.npz")):
            pp, _, _ = load_run(e); pp = pp[:, 0]
            r["spec_ptbxl"] = sens_spec(np.zeros(len(pp)), pp, thr)[1]; r["ptbxl_median"] = float(np.median(pp))
        e = xd / f"{m}_chagas_strong{variant}__chagas_code15{variant}_s{rep}"
        if list(e.glob("predictions/*/agg/*.npz")):
            pc, yc, _ = load_run(e); pc, yc = pc[:, 0], yc[:, 0]
            cu = code if len(yc) == len(code) else code[code.data_length >= 2000]  # 5 s crops (ECG-FM) drop records below 2000 samples
            if len(yc) == len(cu):
                L = cu.data_length.values
                r["code15_auroc_all"] = auc(yc, pc); r["code15_auroc_10s"] = auc(yc[L >= 4000], pc[L >= 4000]); r["code15_auroc_7s"] = auc(yc[L < 4000], pc[L < 4000])
                r["code15_n"] = f"{len(yc)} ({int(yc.sum())} pos; 10 s: {int((L >= 4000).sum())}, {int(yc[L >= 4000].sum())} pos)"
                r["code15_sens_at_thr"], r["code15_spec_at_thr"] = sens_spec(yc, pc, thr)
                r["code15_fmt_auroc_neg"] = auc((L < 4000)[yc == 0].astype(float), pc[yc == 0])  # does the score flag the 7 s format among negatives?
            else:
                r["code15_auroc_all"] = auc(yc, pc); r["code15_n"] = f"{len(yc)} ({int(yc.sum())} pos; metadata mismatch, no length split)"
        rows.append(r)
    df = pd.DataFrame(rows); df.to_csv(ROOT / f"outputs/chagas_strong{variant}{'' if rep == '0' else '_s' + rep}.csv", index=False)
    g = lambda r, k, f="{:.3f}": (f.format(r[k]) if k in r and pd.notna(r[k]) else "–")
    print("\n| Model | AUROC [95 % CI] | AUPRC | <40 | 40–60 | 60–80 | >80 | female | male | sens @ spec 0.90 | spec PTB-XL | CODE-15% self-rep. AUROC all / 10 s / 7 s |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for _, r in df.iterrows():
        ci = r["auroc_ci"]
        print(f"| {r.model} | {r.auroc:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] | {r.auprc:.3f} | " + " | ".join(g(r, f"auroc_age{b}") for b in ["<40", "40-60", "60-80", ">80"]) +
              f" | {g(r, 'auroc_female')} | {g(r, 'auroc_male')} | {g(r, 'sens_at_spec90')} | {g(r, 'spec_ptbxl')} | {g(r, 'code15_auroc_all')} / {g(r, 'code15_auroc_10s')} / {g(r, 'code15_auroc_7s')} |")
    print("\nage-bin counts pos/neg:", {b: df.iloc[0][f"n_age{b}"] for b in ["<40", "40-60", "60-80", ">80"]})
    if "code15_n" in df: print("CODE-15% eval set:", df["code15_n"].dropna().iloc[0] if df["code15_n"].notna().any() else "n/a")
    if "code15_fmt_auroc_neg" in df: print("AUROC(is 7 s | score) among CODE-15% negatives:", {r.model: round(r.code15_fmt_auroc_neg, 3) for _, r in df.iterrows() if pd.notna(r.get("code15_fmt_auroc_neg"))})
    if "code15_spec_at_thr" in df: print("spec on CODE-15% 7 s+10 s negatives at the in-dist spec-0.90 threshold:", {r.model: round(r.code15_spec_at_thr, 3) for _, r in df.iterrows() if pd.notna(r.get("code15_spec_at_thr"))})


if __name__ == "__main__":
    main(*sys.argv[1:])
