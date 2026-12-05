"""Paired bootstrap for model comparisons on the same test set (same resamples for every model).
For each group (train, eval, mode, ratio) all models and seeds are loaded; a model's score on a resample is the mean over
its seeds of the macro-AUROC on that resample; reported: difference, 95 % percentile CI, and the share of resamples in
which the first model is better.  python src/paired.py [B=2000] -> prints markdown, writes outputs/paired.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path("/home/polina.kleidman/ecg-fm-ood")
sys.path.insert(0, str(ROOT / "src"))
from analysis import load_run  # noqa: E402

MODELS = ["ecg_founder", "ecg_jepa_multiblock", "ecg_fm", "cpc", "s4", "net1d"]
NAME = {"ecg_founder": "ECGFounder", "ecg_jepa_multiblock": "ECG-JEPA", "ecg_fm": "ECG-FM", "cpc": "ECG-CPC", "s4": "S4", "net1d": "Net-1D"}
GROUPS = [("acs_chongqing", None, "ACS Chongqing (in distribution)"),
          ("harm6_ptbxl", None, "harm6 PTB-XL (in distribution)"),
          ("harm6_ptbxl", "harm6_code15", "harm6 PTB-XL -> CODE-15% (shift)"),
          ("harm6_ptbxl", "harm6_code15@center", "harm6 PTB-XL -> CODE-15%, per-crop offset removed"),
          ("harm6_ptbxl", "harm6_code15@center+x0.5", "harm6 PTB-XL -> CODE-15%, offset removed and amplitude x 0.5"),
          ("harm6_ptbxl", "harm6_code_testall", "harm6 PTB-XL -> CODE-test (cardiologist labels), raw"),
          ("harm6_ptbxl", "harm6_code_testall@zs", "harm6 PTB-XL -> CODE-test, per-crop z-score"),
          ("harm6_ptbxl", "harm6_georgia", "harm6 PTB-XL -> Georgia (shift)"),
          ("ptbxl_all", None, "PTB-XL all (reproduction)")]


def macro(y, p, idx):
    yy, pp = y[idx], p[idx]
    return float(np.nanmean([roc_auc_score(yy[:, j], pp[:, j]) if 0 < yy[:, j].sum() < len(yy) else np.nan for j in range(y.shape[1])]))


def main(B=2000):
    rng = np.random.default_rng(0); rows = []
    for train, ev, title in GROUPS:
        preds = {}
        for m in MODELS:
            for s in (0, 1, 2, 10, 11, 12):  # 10-12: independent repetitions computed on the second cluster (cluster/merge_remote.py)
                d = ROOT / "outputs/finetuning_linear" / f"{m}_{train}_s{s}" if ev is None else ROOT / "outputs/xdomain/finetuning_linear" / f"{m}_{train}__{ev}_s{s}"
                if d.exists() and list(d.glob("predictions/*/agg/*.npz")):
                    p, y, _ = load_run(d); preds.setdefault(m, []).append((p, y))
        if len(preds) < 2:
            continue
        # models with a longer crop (ECG-JEPA 10 s, ECG-FM 5 s) drop short records on mixed-length test sets; the paired
        # comparison needs identical records, so keep the largest group of models that share one test set
        by_n = {}
        for m in preds:
            by_n.setdefault(preds[m][0][1].shape[0], []).append(m)
        keep = max(by_n.values(), key=len)
        dropped = [NAME[m] for m in preds if m not in keep]
        preds = {m: preds[m] for m in keep}
        if len(preds) < 2:
            continue
        y0 = next(iter(preds.values()))[0][1]
        for m in preds:
            for p, y in preds[m]:
                assert y.shape == y0.shape and (y == y0).all(), f"test sets differ for {m} in {title}"
        if dropped:
            print(f"\n(not comparable in '{title}', different test records: {', '.join(dropped)})")
        n = len(y0); idxs = [rng.integers(0, n, n) for _ in range(B)]
        score = {m: np.array([np.mean([macro(y, p, idx) for p, y in preds[m]]) for idx in idxs]) for m in preds}
        point = {m: np.mean([macro(y, p, np.arange(n)) for p, y in preds[m]]) for m in preds}
        order = sorted(preds, key=lambda m: -point[m])
        print(f"\n### {title} (n = {n}, seeds: " + ", ".join(f"{NAME[m]} {len(preds[m])}" for m in order) + f", B = {B})\n")
        print("| A | B | AUROC A | AUROC B | A − B [95 % CI] | P(A > B) |\n|---|---|---|---|---|---|")
        for i, a in enumerate(order):
            for b in order[i + 1:]:
                dlt = score[a] - score[b]; lo, hi = np.percentile(dlt, [2.5, 97.5]); pr = float((dlt > 0).mean())
                rows.append({"group": title, "A": NAME[a], "B": NAME[b], "auroc_A": point[a], "auroc_B": point[b],
                             "diff": point[a] - point[b], "ci_lo": lo, "ci_hi": hi, "p_a_gt_b": pr})
                print(f"| {NAME[a]} | {NAME[b]} | {point[a]:.3f} | {point[b]:.3f} | {point[a] - point[b]:+.3f} [{lo:+.3f}, {hi:+.3f}]{' *' if lo > 0 or hi < 0 else ''} | {pr:.2f} |")
    pd.DataFrame(rows).to_csv(ROOT / "outputs/paired.csv", index=False)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 2000)
