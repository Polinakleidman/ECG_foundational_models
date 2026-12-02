"""Device / acquisition signature of each dataset, computed on a random sample of its test fold (2026-12-02).

Answers "how do the raw signals differ between datasets" for the error analysis of the CODE-15% shift:
amplitude (raw and after removing the baseline), baseline offset and wander, mains interference (50 vs 60 Hz),
high-frequency content, quantisation step, record length. No labels involved.

  python src/signal_stats.py [n_records=1500]   -> outputs/signal_stats.csv (+ markdown table on stdout)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal

ROOT = Path("/home/polina.kleidman/ecg-fm-ood")
PROC = ROOT / "data/proc"
# name -> (proc dir, row filter on df_memmap or None)
SETS = {
    "PTB-XL": ("ptb-xl/records500", None),
    "CODE-15% (10 s)": ("code15", lambda d: d[(d.strat_fold >= 0) & (d.data_length >= 4000)]),
    "CODE-15% (7 s)": ("code15", lambda d: d[(d.strat_fold >= 0) & (d.data_length < 4000)]),
    "CODE-test": ("code_test", None),
    "SaMi-Trop": ("samitrop", None),
    "SPH": ("sph", None),
    "Chapman": ("chapman", None),
    "Georgia": ("georgia", None),
    "CPSC2018": ("cpsc2018", None),
    "CPSC-Extra": ("cpsc_extra", None),
    "Ningbo": ("ningbo", None),
    "Chongqing": ("chongqing", None),
}
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def record(proc, meta, i):
    fi = int(meta["file_idx"][i])
    mm = np.memmap(proc / str(meta["filenames"][fi]), dtype=np.dtype(str(meta["dtype"])), mode="r", shape=tuple(meta["shape"][fi]))
    s = int(meta["start"][i])
    return np.asarray(mm[s:s + int(meta["length"][i])], dtype=np.float64)


def band(f, p, lo, hi):
    m = (f >= lo) & (f < hi)
    return p[m].sum(axis=0)


def stats_one(x, fs):
    """x: (T, 12). Returns dict of per-record scalars (lead-averaged unless stated)."""
    mean = x.mean(0)
    xc = x - mean
    sos = signal.butter(2, 0.5, "highpass", fs=fs, output="sos")
    xh = signal.sosfiltfilt(sos, xc, axis=0)
    f, p = signal.welch(xc, fs=fs, nperseg=min(len(xc), int(2 * fs)), axis=0)
    tot = p.sum(axis=0) + 1e-20
    d = np.abs(np.diff(x[:, 1])); d = d[d > 1e-9]
    return {
        "offset_abs": np.abs(mean).mean(),                      # |baseline| per lead, averaged
        "std_raw": x.std(0).mean(),
        "std_hp": xh.std(0).mean(),                             # after 0.5 Hz high-pass: amplitude without wander
        "p2p_hp_II": np.percentile(xh[:, 1], 99.5) - np.percentile(xh[:, 1], 0.5),   # ~ QRS peak-to-peak, lead II
        "p2p_hp_V2": np.percentile(xh[:, 7], 99.5) - np.percentile(xh[:, 7], 0.5),
        "frac_lt0.5Hz": (band(f, p, 0, 0.5) / tot).mean(),      # baseline wander
        "frac_50Hz": (band(f, p, 48, 52) / tot).mean(),
        "frac_60Hz": (band(f, p, 58, 62) / tot).mean(),
        "frac_gt40Hz": (band(f, p, 40, 1e9) / tot).mean(),
        "frac_gt100Hz": (band(f, p, 100, 1e9) / tot).mean(),
        "quant_step": float(d.min()) if len(d) else np.nan,     # smallest non-zero sample difference, lead II
        "seconds": len(x) / fs,
        "flat_leads": int((x.std(0) < 1e-6).sum()),
    }


def main(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    rows, lead_rows = [], []
    for name, (d, filt) in SETS.items():
        proc = PROC / d
        if not (proc / "memmap_meta.npz").exists():
            print(f"[{name}] missing", flush=True); continue
        df = pd.read_pickle(proc / "df_memmap.pkl").reset_index(drop=True)
        meta = np.load(proc / "memmap_meta.npz", allow_pickle=True)
        fs = float(meta["meta"].item()["fs"])
        pos = df["data"].astype(int).values if pd.api.types.is_integer_dtype(df["data"]) else np.arange(len(df))  # row -> memmap index
        sel = filt(df) if filt else df
        sel = sel[sel.strat_fold == sel.strat_fold.max()]
        idx = rng.choice(sel.index.values, size=min(n, len(sel)), replace=False)
        rec, hp_std = [], []
        for i in idx:
            x = record(proc, meta, int(pos[i]))
            if len(x) < fs * 2 or not np.isfinite(x).all():
                continue
            rec.append(stats_one(x, fs))
            sos = signal.butter(2, 0.5, "highpass", fs=fs, output="sos")
            hp_std.append(signal.sosfiltfilt(sos, x - x.mean(0), axis=0).std(0))
        r = pd.DataFrame(rec)
        row = {"dataset": name, "n": len(r), "fs": fs}
        row.update({k: float(r[k].median()) for k in r.columns})
        rows.append(row)
        lead_rows.append({"dataset": name, **{l: float(v) for l, v in zip(LEADS, np.median(np.array(hp_std), axis=0))}})
        print(f"[{name}] n={len(r)} fs={fs} std_raw={row['std_raw']:.3f} std_hp={row['std_hp']:.3f} p2p_II={row['p2p_hp_II']:.2f}", flush=True)
    out = pd.DataFrame(rows); out.to_csv(ROOT / "outputs/signal_stats.csv", index=False)
    pd.DataFrame(lead_rows).to_csv(ROOT / "outputs/signal_stats_leads.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(out.round(4).to_string(index=False))
        print(pd.DataFrame(lead_rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1500)
