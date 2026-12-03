"""Post-hoc analysis of exported benchmark predictions.

Each run exports `predictions/<finetune_dataset>_version_<v>/agg/test_0_epoch_<e>_agg.npz`
with `preds` (N x C sigmoid-free logits? -> we apply sigmoid if outside [0,1]), `targs` (N x C), `lbl_itos`.
The N test rows are, in order, the rows of df_memmap.pkl with strat_fold == max (after the upstream
per-dataset row filters), so metadata (age, sex) can be attached by replaying that selection.

CLI:
  python src/analysis.py run_dir [--proc data/proc/ptb-xl/records500 --dataset ptbxl] [--out results.json]
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score


# ----------------------------------------------------------------------------- metrics
def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def to_prob(preds):
    preds = np.asarray(preds, dtype=np.float64)
    return preds if (preds.min() >= 0 and preds.max() <= 1) else _sigmoid(preds)


def macro_auroc(y, p, labels=None):
    aucs = {}
    for i in range(y.shape[1]):
        if 0 < y[:, i].sum() < len(y):
            aucs[labels[i] if labels is not None else i] = roc_auc_score(y[:, i], p[:, i])
    return float(np.mean(list(aucs.values()))) if aucs else float("nan"), aucs


def macro_auprc(y, p):
    v = [average_precision_score(y[:, i], p[:, i]) for i in range(y.shape[1]) if 0 < y[:, i].sum() < len(y)]
    return float(np.mean(v)) if v else float("nan")


def ece(y, p, n_bins=15):
    """Expected calibration error, pooled over all (sample, label) pairs."""
    y, p = y.ravel(), p.ravel()
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    e = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)


def reliability(y, p, n_bins=15):
    y, p = y.ravel(), p.ravel()
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = idx == b
        rows.append({"bin": b, "conf": float(p[m].mean()) if m.any() else None,
                     "acc": float(y[m].mean()) if m.any() else None, "n": int(m.sum())})
    return rows


def per_label_ece(y, p, labels=None, n_bins=15):
    """ECE computed separately per label and averaged (macro). Avoids the pooled ECE being dominated by the
    overwhelming number of easy negatives in sparse multi-label targets."""
    vals = {}
    for j in range(y.shape[1]):
        if y[:, j].sum() > 0:
            vals[labels[j] if labels is not None else str(j)] = ece(y[:, j], p[:, j], n_bins)
    return (float(np.mean(list(vals.values()))) if vals else float("nan")), vals


def sens_spec(y, p, thr):
    """Sensitivity / specificity of a single binary column at a fixed threshold."""
    yhat = p >= thr
    pos, neg = y == 1, y == 0
    sens = float(yhat[pos].mean()) if pos.any() else float("nan")
    spec = float((~yhat[neg]).mean()) if neg.any() else float("nan")
    return sens, spec


def threshold_at_specificity(y, p, target=0.9):
    """Smallest threshold whose specificity on (y, p) is >= target (for transferring an operating point)."""
    neg = p[y == 0]
    return float(np.quantile(neg, target)) if len(neg) else 0.5


def bootstrap_ci(fn, y, p, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        vals.append(fn(y[i], p[i]))
    return float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))


def bootstrap_cis(y, p, n=1000, seed=0):
    """95 % percentile intervals of macro-AUROC and macro-AUPRC from the same resamples of test records."""
    rng = np.random.default_rng(seed)
    a, b = [], []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        a.append(macro_auroc(y[i], p[i])[0]); b.append(macro_auprc(y[i], p[i]))
    q = lambda v: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5)))  # noqa: E731
    return q(a), q(b)


# ----------------------------------------------------------------------------- loading
def latest_npz(run_dir: Path):
    files = sorted(run_dir.glob("predictions/*/agg/test_0_epoch_*_agg.npz"))
    if not files:
        raise FileNotFoundError(f"no exported predictions under {run_dir}")
    return files[-1]


def load_run(run_dir: Path):
    z = np.load(latest_npz(run_dir), allow_pickle=True)
    return to_prob(z["preds"]), np.asarray(z["targs"], dtype=np.float64), [str(s) for s in z["lbl_itos"]]


def test_metadata(proc_dir: Path, dataset: str, n_expected: int | None = None):
    """Replay the upstream test-split selection to get age/sex per test row (same order as preds).

    The dataloader silently drops records shorter than the model's crop (2.5 s for most models, 5 s for ECG-FM, 10 s for
    ECG-JEPA), so on the "<ds>all" variants with mixed record lengths the number of test rows depends on the model.
    With n_expected, the minimum-length cut that reproduces the number of prediction rows is used."""
    full = pd.read_pickle(proc_dir / "df_memmap.pkl")
    min_len = {"cpsc2018": 5000, "cpsc_extra": 5000, "georgia": 5000, "ningbo": 5000, "code15": 4000, "code_test": 4000}
    cuts = [min_len[dataset]] if dataset in min_len else [0]  # "<ds>all" = no length filter (see harm6.prepare)
    if n_expected is not None:
        cuts += [c for c in (0, 1000, 1250, 2000, 2500, 4000, 5000) if c not in cuts]
    for cut in cuts:
        df = full[full["data_length"] >= cut] if cut and "data_length" in full.columns else full
        if dataset.startswith("code15"):
            df = df[df.strat_fold >= 0]
        df = df[df.strat_fold == df.strat_fold.max()].copy()
        if n_expected is None or len(df) == n_expected:
            break
    out = pd.DataFrame(index=range(len(df)))
    out["age"] = pd.to_numeric(df["age"].values, errors="coerce") if "age" in df else np.nan
    sex = df["sex"].astype(str).str.lower().values if "sex" in df else np.array(["unknown"] * len(df))
    out["sex"] = np.where(np.isin(sex, ["m", "male", "true", "1"]), "male",
                          np.where(np.isin(sex, ["f", "female", "false", "0"]), "female", "unknown"))
    out["age_bin"] = pd.cut(out["age"], [0, 40, 60, 80, 200], labels=["<40", "40-60", "60-80", ">80"]).astype(str)
    return out


ROOT = Path("/home/polina.kleidman/ecg-fm-ood")
PROC = {"ptbxl": "ptb-xl/records500", "code15": "code15", "code_test": "code_test", "chapman": "chapman", "sph": "sph",
        "cpsc2018": "cpsc2018", "cpsc_extra": "cpsc_extra", "georgia": "georgia", "ningbo": "ningbo", "samitrop": "samitrop",
        "chongqing": "chongqing", "ptb": "ptb", "strong": "chagas_strong"}
RUN_RE = re.compile(r"(.+?)_((?:harm6_\w+?|chagas_\w+?|acs_\w+?|ptbxl_\w+?|code15_diag|code_test|chapman|sph|ningbo|georgia|cpsc2018|cpsc_extra|ptb)(?:@[\w+.]+?)?)"
                    r"(?:__(\S+?))?_s(\d+)(?:_r([\d.]+))?$")


def infer_proc(run_dir: Path):
    """(proc_dir, dataset) of the *evaluated* dataset, from the run-dir name (see collect.py for the naming)."""
    m = RUN_RE.match(run_dir.name)
    if not m:
        return None, None
    ev = (m.group(3) or m.group(2)).split("@")[0]  # "@<spec>" = evaluation-time input transform (src/input_tfm.py), same data
    base = re.sub(r"^(harm6_|chagas_|acs_)", "", ev)
    base = "ptbxl" if base.startswith("ptbxl") else {"code15_diag": "code15"}.get(base, base)
    base = base[:-3] if base.endswith("_7s") else base  # chagas_code15_7s -> code15
    key = base[:-3] if base.endswith("all") and base[:-3] in PROC else base  # code15all -> code15 proc dir
    return (ROOT / "data/proc" / PROC[key], base) if key in PROC else (None, None)


# ----------------------------------------------------------------------------- main
def analyse(run_dir: Path, proc_dir: Path | None, dataset: str | None, n_boot=1000):
    p, y, labels = load_run(run_dir)
    m_auc, per_label = macro_auroc(y, p, labels)
    ci_auc, ci_ap = bootstrap_cis(y, p, n_boot)
    res = {"run": str(run_dir), "n_test": int(len(y)), "labels": labels, "n_boot": int(n_boot),
           "macro_auroc": m_auc, "macro_auroc_ci": ci_auc,
           "macro_auprc": macro_auprc(y, p), "macro_auprc_ci": ci_ap, "ece": ece(y, p), "per_label_auroc": per_label,
           "macro_ece": per_label_ece(y, p, labels)[0], "per_label_ece": per_label_ece(y, p, labels)[1],
           "reliability": reliability(y, p)}
    if proc_dir is not None and dataset is not None:
        meta = test_metadata(proc_dir, dataset, n_expected=len(y))
        if len(meta) != len(y):
            res["subgroup_warning"] = f"metadata rows {len(meta)} != predictions {len(y)}; subgroup analysis skipped"
        else:
            sub = {}
            for col in ["sex", "age_bin"]:
                for g, idx in meta.groupby(col).indices.items():
                    if len(idx) >= 50:
                        sub[f"{col}={g}"] = {"n": int(len(idx)), "macro_auroc": macro_auroc(y[idx], p[idx])[0],
                                             "ece": ece(y[idx], p[idx]), "macro_ece": per_label_ece(y[idx], p[idx])[0]}
            res["subgroups"] = sub
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--proc", type=Path, default=None)
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--auto", action="store_true", help="infer --proc/--dataset from the run-dir name")
    a = ap.parse_args()
    if a.auto and a.proc is None:
        a.proc, a.dataset = infer_proc(a.run_dir)
    r = analyse(a.run_dir, a.proc, a.dataset, a.n_boot)
    txt = json.dumps(r, indent=1, default=float)
    (a.out or (a.run_dir / "analysis.json")).write_text(txt)
    print({k: v for k, v in r.items() if k not in ("reliability", "per_label_auroc")})
