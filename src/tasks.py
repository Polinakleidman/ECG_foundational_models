"""Extra finetune datasets for the patched upstream `main_lite_ecg.py`.

Registry of task names -> (num_classes, lbl_itos, prepare(df_mapped) -> df_mapped with 'label' column of multi-hot float32).
Names:
  harm6_<ds>        shared 6-label vocabulary (see harm6.py); ds in ptbxl, code15, code_test, chapman, sph, cpsc2018, cpsc_extra, georgia, ningbo
  chagas_code15     CODE-15% with Challenge-2025 self-reported Chagas labels (1 label)
  chagas_samitrop   SaMi-Trop, all positive (evaluation only: sensitivity)
  chagas_ptbxl      PTB-XL, all negative (evaluation only: specificity)
  acs_chongqing     Chongqing ACS 2026: [STEMI, NSTEMI, UA, OMI, AMI, CTO]
"""
from pathlib import Path

import numpy as np
import pandas as pd

import harm6

RAW = Path("/l/users/polina.kleidman/ecg-fm-ood/data/raw")
CHAGAS = ["CHAGAS"]
ACS = ["STEMI", "NSTEMI", "UA", "OMI", "AMI", "CTO"]


def _vec(x):
    return np.asarray(x, dtype=np.float32)


def chagas_code15(df):
    lab = pd.read_csv(RAW / "chagas" / "code15_chagas_labels.csv").set_index("exam_id")["chagas"]
    df = df[df.strat_fold >= 0]
    df = df[df["data_length"] >= 4000] if "data_length" in df else df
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
