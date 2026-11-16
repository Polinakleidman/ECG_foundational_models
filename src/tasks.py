"""Extra finetune datasets for the patched upstream `main_lite_ecg.py`.

Registry of task names -> (num_classes, lbl_itos, prepare(df_mapped) -> df_mapped with 'label' column of multi-hot float32).
Names:
  harm6_<ds>        shared 6-label vocabulary (see harm6.py); ds in ptbxl, code15, code_test, chapman, sph, cpsc2018, cpsc_extra, georgia, ningbo
  chagas_code15     CODE-15% with Challenge-2025 self-reported Chagas labels (1 label)
  chagas_strong     SaMi-Trop confirmed positives vs 10 s CODE-15% self-reported negatives (patient-level folds)
  chagas_samitrop   SaMi-Trop, all positive (evaluation only: sensitivity)
  chagas_ptbxl      PTB-XL, all negative (evaluation only: specificity)
  acs_chongqing     Chongqing ACS 2026: [STEMI, NSTEMI, UA, OMI, AMI, CTO]
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

import harm6

# Label files live in the NFS home copy (Lustre /l/users is unreliable since 2026-10-30, see notes/plan.md).
LABELS = Path("/home/polina.kleidman/ecg-fm-ood/data/labels")
# CODE-15% has 345k ECGs in 100 strat folds (train = folds < 98, val = 98, test = 99 in the upstream split). 100 epochs
# on 338k records do not fit the 12 h job limit (ECG-JEPA alone needs ~85 min/epoch), so CODE-15% *training* tasks
# keep only the first CODE15_TRAIN_FOLDS folds (default 10 -> ~34.5k records, 2x PTB-XL) plus the val/test folds.
# Evaluation-only use (cross-domain on the test fold) is unaffected. Documented protocol deviation.
CODE15_TRAIN_FOLDS = int(os.environ.get("CODE15_TRAIN_FOLDS", "10"))
# Label efficiency: LABEL_RATIO (percent, default 100) keeps a random fraction of the *training* rows
# (strat_fold < max-1) of an extra task; the val and test folds are untouched. The subset is drawn with
# LABEL_SEED (defaults to PYTHONHASHSEED, i.e. the repetition index), so all models see the same subset.
LABEL_RATIO = float(os.environ.get("LABEL_RATIO", "100"))
LABEL_SEED = int(os.environ.get("LABEL_SEED", os.environ.get("PYTHONHASHSEED", "0")))
CHAGAS = ["CHAGAS"]
ACS = ["STEMI", "NSTEMI", "UA", "OMI", "AMI", "CTO"]


def _vec(x):
    return np.asarray(x, dtype=np.float32)


def code15_subset(df):
    """Keep CODE-15% training folds < CODE15_TRAIN_FOLDS plus the upstream val/test folds (max-1, max)."""
    if "strat_fold" not in df or df.strat_fold.max() < 90:
        return df
    mx = df.strat_fold.max()
    return df[(df.strat_fold < CODE15_TRAIN_FOLDS) | (df.strat_fold >= mx - 1)]


def label_subsample(df):
    """Keep LABEL_RATIO % of the training rows (random, fixed seed); val/test folds complete."""
    if LABEL_RATIO >= 100 or "strat_fold" not in df:
        return df
    mx = df.strat_fold.max()
    train = df.index[df.strat_fold < mx - 1]
    n_keep = max(1, int(round(len(train) * LABEL_RATIO / 100)))
    keep = np.random.default_rng(LABEL_SEED).choice(train, size=n_keep, replace=False)
    print(f"label_subsample: ratio {LABEL_RATIO}% -> {n_keep} of {len(train)} training rows (seed {LABEL_SEED})")
    return df[df.index.isin(keep) | (df.strat_fold >= mx - 1)]


def chagas_code15(df):
    lab = pd.read_csv(LABELS / "code15_chagas_labels.csv").set_index("exam_id")["chagas"]
    # No record-length filter: 61% of CODE-15% traces are 2934 samples (7.3 s at 400 Hz) and they hold 95% of the
    # Chagas positives (6242 of 6559; the 4096-sample traces have 317). Training uses 2.5 s crops anyway.
    df = code15_subset(df[df.strat_fold >= 0])
    key = "id_exam" if "id_exam" in df.columns else "exam_id"
    y = df[key].map(lab)
    df = df[y.notna()].copy()
    df["label"] = y[y.notna()].astype(float).apply(lambda v: _vec([v]))
    return df


def chagas_code15_7s(df):
    """Chagas follow-up (2026-11-13): train only on the 7 s (2934-sample) CODE-15% traces, where 95 % of the self-reported
    positives are, so the model cannot use the 7 s-vs-10 s acquisition signature as a shortcut. Val/test folds unchanged."""
    df = chagas_code15(df)
    mx = df.strat_fold.max()
    keep = (df.strat_fold >= mx - 1) | (df.data_length < 4000)
    print(f"chagas_code15_7s: training rows {int((df.strat_fold < mx - 1).sum())} -> {int((keep & (df.strat_fold < mx - 1)).sum())}")
    return df[keep]


def chagas_strong(df):
    """Confirmed-label Chagas: SaMi-Trop positives vs 10 s CODE-15% self-reported negatives (data/proc/chagas_strong)."""
    df = df.copy()
    df["label"] = df["chagas"].astype(float).apply(lambda v: _vec([v]))
    return df


def chagas_const(value):
    def f(df):
        df = df.copy()
        df["label"] = [_vec([value])] * len(df)
        return df
    return f


def acs_chongqing(df):
    df = df.copy()
    df["label"] = df[ACS].apply(lambda r: _vec(r.values), axis=1)
    return df


def harm6_factory(ds):
    if ds == "code15":
        return lambda df: harm6.prepare(code15_subset(df), ds)
    return lambda df: harm6.prepare(df, ds)


def resolve(name):
    """-> (num_classes, lbl_itos, prepare_fn) or None if not an extra task."""
    r = _resolve(name)
    if r is None:
        return None
    n, lbls, prep = r
    return n, lbls, (lambda df, _p=prep: label_subsample(_p(df)))


def _resolve(name):
    if name.startswith("harm6_"):
        return len(harm6.LABELS), harm6.LABELS, harm6_factory(name[len("harm6_"):])
    reg = {
        "chagas_code15": (1, CHAGAS, chagas_code15),
        "chagas_code15_7s": (1, CHAGAS, chagas_code15_7s),
        "chagas_strong": (1, CHAGAS, chagas_strong),
        "chagas_samitrop": (1, CHAGAS, chagas_const(1.0)),
        "chagas_ptbxl": (1, CHAGAS, chagas_const(0.0)),
        "acs_chongqing": (len(ACS), ACS, acs_chongqing),
    }
    return reg.get(name)


def summary(df):
    y = np.stack(df["label"].values)
    return {"n": len(df), "pos": [int(v) for v in y.sum(0)]}
