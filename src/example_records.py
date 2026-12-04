"""Example records for the offset figure: for PTB-XL, CODE-15% (10 s) and CODE-15% (7 s) the test-fold record whose
baseline offset and lead II amplitude are closest to the medians of the first 300 test records of its group. No labels involved.
  python src/example_records.py  -> outputs/example_records.npz (12 leads each, in mV as stored, plus the sampling rate)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/home/polina.kleidman/ecg-fm-ood")
sys.path.insert(0, str(ROOT / "src"))
from signal_stats import PROC, record  # noqa: E402

SETS = {"ptbxl": ("ptb-xl/records500", 500, None),
        "code15_10s": ("code15", 400, lambda d: d[d.data_length >= 4000]),
        "code15_7s": ("code15", 400, lambda d: d[d.data_length < 4000])}
out = {}
for name, (sub, fs, flt) in SETS.items():
    proc = PROC / sub
    df = pd.read_pickle(proc / "df_memmap.pkl"); meta = np.load(proc / "memmap_meta.npz", allow_pickle=True)
    df = df[df.strat_fold == df.strat_fold.max()]
    if flt is not None:
        df = flt(df)
    idx = df["data"].values[:300]
    off, amp = [], []
    for i in idx:
        r = record(proc, meta, int(i)); off.append(np.abs(r.mean(0)).mean())
        l2 = r[:, 1] - r[:, 1].mean(); amp.append(np.percentile(l2, 99.8) - np.percentile(l2, 0.2))   # lead II peak-to-peak
    off, amp = np.array(off), np.array(amp)
    # typical in both respects: closest to the group medians of baseline offset and lead II amplitude
    k = int(np.argmin(np.abs(off - np.median(off)) / (np.median(off) + 0.05) + np.abs(amp - np.median(amp)) / np.median(amp)))
    x = record(proc, meta, int(idx[k])).astype(np.float32)
    out[name] = x; out[name + "_fs"] = fs
    print(f"{name}: n={len(idx)} medians: offset {np.median(off):.3f} mV, lead II amplitude {np.median(amp):.2f} mV; chosen record: {off[k]:.3f} mV, {amp[k]:.2f} mV, lead II mean {x[:, 1].mean():+.3f} mV")
np.savez_compressed(ROOT / "outputs/example_records.npz", **out)
