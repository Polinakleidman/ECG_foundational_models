"""Preprocess the datasets that upstream does not know: SaMi-Trop (Chagas positives) and Chongqing ACS 2026.

Produces the same memmap layout as upstream (df_memmap.pkl + memmap.npy) so run_bench.sh can use them.
  python src/prepare_extra.py samitrop chongqing chagas_strong
"""
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

BENCH = Path("/home/polina.kleidman/ecg-fm-ood/ecg-fm-benchmarking/code")
sys.path.insert(0, str(BENCH))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from clinical_ts.utils.ecg_utils import channel_stoi_canonical, resample_data  # noqa: E402
from clinical_ts.utils.stratify import stratify  # noqa: E402
from clinical_ts.data.time_series_dataset_utils import (  # noqa: E402
    dataset_add_mean_col, dataset_add_std_col, dataset_add_length_col, dataset_get_stats,
    save_dataset, reformat_as_memmap)
from tasks import ACS  # noqa: E402

RAW = Path("/l/users/polina.kleidman/ecg-fm-ood/data/raw")
OUT = Path("/home/polina.kleidman/ecg-fm-ood/data/proc")
CODE_LEADS = ["i", "ii", "iii", "avr", "avl", "avf", "v1", "v2", "v3", "v4", "v5", "v6"]  # CODE hdf5 lead order


def finish(df, target, fs):
    dataset_add_mean_col(df, data_folder=target)
    dataset_add_std_col(df, data_folder=target)
    dataset_add_length_col(df, data_folder=target)
    mean, std = dataset_get_stats(df)
    save_dataset(df, {}, mean, std, target)
    reformat_as_memmap(df=df, target_filename=target / "memmap.npy", fs=fs, channel_itos="canonical", data_folder=target)
    print(f"[{target.name}] {len(df)} records -> memmap done", flush=True)


def prepare_samitrop():
    """SaMi-Trop: exams.hdf5 has only 'tracings' (1631 x 4096 x 12, 400 Hz); row order == exams.csv order
    (same convention as the Challenge-2025 prepare_samitrop_data.py). All Chagas-positive. Eval only."""
    src, target = RAW / "samitrop", OUT / "samitrop"
    if (target / "memmap_meta.npz").exists():
        print("[samitrop] exists"); return
    target.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(src / "exams.csv")
    rows = []
    with h5py.File(src / "exams.hdf5", "r") as f:
        tr = f["tracings"]
        assert len(tr) == len(meta), (len(tr), len(meta))
        for k in range(len(tr)):
            m = meta.iloc[k]
            sig = tr[k].astype(np.float32)  # (4096, 12)
            data = resample_data(sigbufs=sig, channel_stoi=channel_stoi_canonical, channel_labels=CODE_LEADS,
                                 fs=400, target_fs=400, channels=12)
            fn = f"{int(m['exam_id'])}.npy"; np.save(target / fn, data)
            rows.append({"data": Path(fn), "exam_id": int(m["exam_id"]), "label": [0], "chagas": 1,
                         "age": float(m["age"]), "sex": "male" if bool(m["is_male"]) else "female",
                         "dataset": "samitrop", "strat_fold": 0})
    df = pd.DataFrame(rows)
    finish(df, target, fs=400)


def _memmap_record(proc, meta, i):
    """One record (length x 12 float32) from an upstream memmap (meta = memmap_meta.npz)."""
    fi = int(meta["file_idx"][i])
    mm = np.memmap(proc / str(meta["filenames"][fi]), dtype=np.dtype(str(meta["dtype"])), mode="r", shape=tuple(meta["shape"][fi]))
    s = int(meta["start"][i]); return np.asarray(mm[s:s + int(meta["length"][i])], dtype=np.float32)


def prepare_chagas_strong(strat_folds=10, seed=0):
    """Chagas with *confirmed* labels (2026-11-16 follow-up): SaMi-Trop (1631 serologically confirmed positives, all 10 s
    TNMG records) vs the 10 s (>= 4000-sample) CODE-15% records whose self-reported Chagas label is 0, from the same
    CODE-15% folds the weak-label task uses (train folds 0-9, val 98, test 99). Same acquisition format on both sides,
    so the 7 s / 10 s signature cannot act as a shortcut. SaMi-Trop has one exam per patient -> random 10 folds;
    CODE-15% negatives keep their patient-disjoint folds: 0-7 -> train, 98 -> 8 (val), 99 -> 9 (test).
    Reads both existing memmaps (no raw data), writes data/proc/chagas_strong."""
    target = OUT / "chagas_strong"
    if (target / "memmap_meta.npz").exists():
        print("[chagas_strong] exists"); return
    target.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    rows = []
    # SaMi-Trop
    proc = OUT / "samitrop"; df = pd.read_pickle(proc / "df_memmap.pkl"); meta = np.load(proc / "memmap_meta.npz", allow_pickle=True)
    folds = rng.permutation(len(df)) % strat_folds
    for k, (i, r) in enumerate(df.iterrows()):
        fn = f"sami_{int(r['exam_id'])}.npy"; np.save(target / fn, _memmap_record(proc, meta, i))
        rows.append({"data": Path(fn), "exam_id": int(r["exam_id"]), "patient_id": f"sami_{int(r['exam_id'])}", "label": [0], "chagas": 1,
                     "age": float(r["age"]), "sex": str(r["sex"]), "dataset": "samitrop", "strat_fold": int(folds[k])})
    # CODE-15% 10 s self-reported negatives
    proc = OUT / "code15"; df = pd.read_pickle(proc / "df_memmap.pkl"); meta = np.load(proc / "memmap_meta.npz", allow_pickle=True)
    lab = pd.read_csv(Path("/home/polina.kleidman/ecg-fm-ood/data/labels/code15_chagas_labels.csv")).set_index("exam_id")["chagas"]
    df = df.reset_index(drop=True)
    y = df["id_exam"].map(lab)
    fold_map = {**{f: f for f in range(8)}, 98: 8, 99: 9}
    sel = df[(df.strat_fold.isin(list(fold_map))) & (df.data_length >= 4000) & (y == 0)]
    for i, r in sel.iterrows():
        fn = f"code_{int(r['id_exam'])}.npy"; np.save(target / fn, _memmap_record(proc, meta, i))
        rows.append({"data": Path(fn), "exam_id": int(r["id_exam"]), "patient_id": f"code_{int(r['id_patient'])}", "label": [0], "chagas": 0,
                     "age": float(r["age"]), "sex": str(r["sex"]), "dataset": "code15", "strat_fold": fold_map[int(r["strat_fold"])]})
    df = pd.DataFrame(rows)
    print("[chagas_strong] records", len(df), "positives", int(df.chagas.sum()), "per fold:", df.groupby("strat_fold").chagas.agg(["size", "sum"]).to_dict("index"), flush=True)
    finish(df, target, fs=400)


def prepare_chongqing(strat_folds=10):
    """Chongqing ACS: WFDB records in ECG_row_data (.dat/.hea), 500 Hz, 10 s; labels from CSV/train.csv (test.csv has none)."""
    import wfdb
    src, target = RAW / "chongqing_acs", OUT / "chongqing"
    if (target / "memmap_meta.npz").exists():
        print("[chongqing] exists"); return
    target.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(next(src.rglob("train.csv")))
    recdir = {p.stem: p for p in src.rglob("*.hea")}
    rows, bad = [], []
    for _, r in meta.iterrows():
        stem = Path(r["ecg_row_record"]).stem
        if stem not in recdir:
            continue
        try:
            sig, hdr = wfdb.rdsamp(str(recdir[stem].with_suffix("")))
        except Exception as e:  # a few records may be corrupt; skip and report
            bad.append((stem, repr(e)[:80])); continue
        data = resample_data(sigbufs=sig.astype(np.float32), channel_stoi=channel_stoi_canonical,
                             channel_labels=[s.lower() for s in hdr["sig_name"]], fs=hdr["fs"], target_fs=500, channels=12)
        fn = f"{stem}.npy"; np.save(target / fn, data)
        row = {"data": Path(fn), "patient_id": r["Patient_id"], "age": float(r["age"]),
               "sex": "male" if int(r["gender"]) == 1 else "female", "dataset": "chongqing"}
        row.update({k: int(r[k]) for k in ACS})
        rows.append(row)
    print(f"[chongqing] skipped {len(bad)} unreadable records: {bad[:5]}", flush=True)
    df = pd.DataFrame(rows)
    df["label"] = df[ACS].values.tolist()
    # patient-level stratified folds on the ACS labels
    pat = df.groupby("patient_id")["label"].apply(lambda x: [i for v in x for i, b in enumerate(v) if b])
    folds = stratify(list(pat.values), list(range(len(ACS))), [1. / strat_folds] * strat_folds,
                     samples_per_group=list(df.groupby("patient_id").size().loc[pat.index].values))
    df["strat_fold"] = -1
    pids = np.array(pat.index)
    for i, idx in enumerate(folds):
        df.loc[df.patient_id.isin(pids[idx]), "strat_fold"] = i
    finish(df, target, fs=500)


if __name__ == "__main__":
    for n in sys.argv[1:] or ["samitrop", "chongqing"]:
        try:
            {"samitrop": prepare_samitrop, "chongqing": prepare_chongqing, "chagas_strong": prepare_chagas_strong}[n]()
        except Exception as e:
            print(f"[{n}] FAILED: {type(e).__name__}: {e}", flush=True)
