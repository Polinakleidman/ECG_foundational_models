"""Harmonized 6-label ECG vocabulary shared across datasets (= the CODE-15% label set).

Used by the patched upstream `main_lite_ecg.py` for `--finetune-dataset harm6_<dataset>`.
Label order is fixed so that a model trained on one dataset can be evaluated on another.
"""
import numpy as np

LABELS = ["1AVB", "RBBB", "LBBB", "SBRAD", "AFIB", "STACH"]

# dataset -> (candidate label columns in df_mapped, {harmonized: set(dataset-specific tokens)})
# Only *complete* bundle branch blocks count (matches the CODE definition); incomplete ones are ignored.
_CINC = {
    "1AVB": {"1st degree av block"},
    "RBBB": {"right bundle branch block", "complete right bundle branch block"},
    "LBBB": {"left bundle branch block", "complete left bundle branch block"},
    "SBRAD": {"sinus bradycardia"},
    "AFIB": {"atrial fibrillation"},
    "STACH": {"sinus tachycardia"},
}
MAPS = {
    # PTB-XL scp codes (column label_all = all scp statements regardless of likelihood, as upstream)
    "ptbxl": (["label_all"], {"1AVB": {"1AVB"}, "RBBB": {"CRBBB"}, "LBBB": {"CLBBB"},
                              "SBRAD": {"SBRAD"}, "AFIB": {"AFIB"}, "STACH": {"STACH"}}),
    # Chapman Diagnostics.xlsx: Beat conditions + Rhythm names
    "chapman": (["label_all"], {"1AVB": {"1AVB"}, "RBBB": {"RBBB"}, "LBBB": {"LBBB"},
                                "SBRAD": {"SB"}, "AFIB": {"AFIB"}, "STACH": {"ST"}}),
    # SPH AHA codes (primary statement without modifiers). 82 = "Prolonged PR interval" (AHA term for 1st-degree AV block)
    "sph": (["label_primary"], {"1AVB": {"82"}, "RBBB": {"106"}, "LBBB": {"104"},
                                "SBRAD": {"22"}, "AFIB": {"50"}, "STACH": {"21"}}),
    # PhysioNet/CinC 2021 sources: diagnosis names from "Label mappings 2021.xlsx"
    "cpsc2018": (["label", "labels"], _CINC),
    "cpsc_extra": (["label", "labels"], _CINC),
    "georgia": (["label", "labels"], _CINC),
    # Ningbo: upstream prepare_data_ningbo maps SNOMED codes to the abbreviations of "Label mappings 2021.xlsx"
    # (sheet Ningbo): AF = atrial flutter (164890007), AFIB = atrial fibrillation (164889003, absent in Ningbo),
    # CRBBB/CLBBB = complete blocks, RBBB/LBBB = unspecified (counted as complete, as for Chapman).
    "ningbo": (["label", "labels"], {"1AVB": {"1AVB"}, "RBBB": {"CRBBB", "RBBB"}, "LBBB": {"CLBBB", "LBBB"},
                                     "SBRAD": {"SB"}, "AFIB": {"AFIB"}, "STACH": {"ST"}}),
}
# CODE-15% / CODE-test / SaMi-Trop: column "label" already holds indices into LABELS (upstream prepare_data_ribeiro_full)
_CODE_LIKE = {"code15", "code_test", "samitrop"}

# upstream per-dataset row filters (keep identical to main_lite_ecg.setup_dataset)
_MIN_LEN = {"cpsc2018": 5000, "cpsc_extra": 5000, "georgia": 5000, "ningbo": 5000,
            "code15": 4000, "code_test": 4000}


def _pick_col(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    raise KeyError(f"none of {candidates} in columns {list(df.columns)[:30]}")


def encode_row(tokens, mapping):
    v = np.zeros(len(LABELS), dtype=np.float32)
    toks = {str(t).strip().lower() for t in tokens}
    for i, lab in enumerate(LABELS):
        if any(t.lower() in toks for t in mapping[lab]):
            v[i] = 1.0
    return v


def prepare(df, dataset):
    """Return df with a 'label' column of 6-dim float32 multi-hot vectors; apply upstream row filters."""
    df = df.copy()
    # "<ds>all" (e.g. code15all): same labels, but *no* record-length filter -> ablation of the upstream length cut
    all_lengths = dataset.endswith("all") and dataset[:-3] in _MIN_LEN
    dataset = dataset[:-3] if all_lengths else dataset
    if not all_lengths and dataset in _MIN_LEN and "data_length" in df.columns:
        df = df[df["data_length"] >= _MIN_LEN[dataset]]
    if dataset == "code15":
        df = df[df.strat_fold >= 0]
    if dataset in _CODE_LIKE:
        df["label"] = df["label"].apply(lambda idx: np.isin(np.arange(len(LABELS)), list(idx)).astype(np.float32))
        return df
    cols, mapping = MAPS[dataset]
    col = _pick_col(df, cols)
    df["label"] = df[col].apply(lambda toks: encode_row(toks, mapping))
    return df


def summary(df):
    y = np.stack(df["label"].values)
    return {lab: int(y[:, i].sum()) for i, lab in enumerate(LABELS)} | {"n": len(df)}
