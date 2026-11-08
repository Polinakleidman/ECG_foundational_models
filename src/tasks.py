"""Extra finetune datasets for the patched upstream `main_lite_ecg.py`.

Registry of task names -> (num_classes, lbl_itos, prepare(df_mapped) -> df_mapped with 'label' column of multi-hot float32).
Names:
  harm6_<ds>        shared 6-label vocabulary (see harm6.py); ds in ptbxl, code15, code_test, chapman, sph, cpsc2018, cpsc_extra, georgia, ningbo
  chagas_code15     CODE-15% with Challenge-2025 self-reported Chagas labels (1 label)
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
    if name.startswith("harm6_"):
        return len(harm6.LABELS), harm6.LABELS, harm6_factory(name[len("harm6_"):])
    reg = {
        "chagas_code15": (1, CHAGAS, chagas_code15),
        "chagas_samitrop": (1, CHAGAS, chagas_const(1.0)),
        "chagas_ptbxl": (1, CHAGAS, chagas_const(0.0)),
        "acs_chongqing": (len(ACS), ACS, acs_chongqing),
    }
    return reg.get(name)


def summary(df):
    y = np.stack(df["label"].values)
    return {"n": len(df), "pos": [int(v) for v in y.sum(0)]}
