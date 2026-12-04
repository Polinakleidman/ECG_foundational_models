"""Physical subset of data/proc/code15 for the remote bundle: only the records that src/tasks.py:code15_subset() keeps
(training folds < 10 plus the validation and test folds 98, 99; 41,419 of 345,109 records). The memmap is rewritten
contiguously and df_memmap.pkl is re-indexed; mean.npy, std.npy and lbl_itos.pkl are copied unchanged (dataset-level
statistics of the full set, used by the `match` input transform).   python make_code15_subset.py SRC_DIR DST_DIR"""
import shutil, sys
from pathlib import Path

import numpy as np
import pandas as pd

src, dst = Path(sys.argv[1]), Path(sys.argv[2]); dst.mkdir(parents=True, exist_ok=True)
m = np.load(src / "memmap_meta.npz", allow_pickle=True)
start, length, fidx, shape = m["start"], m["length"], m["file_idx"], m["shape"]
df = pd.read_pickle(src / "df_memmap.pkl")
mx = df.strat_fold.max()
keep = df[(df.strat_fold < 10) | (df.strat_fold >= mx - 1)].copy()
old = keep["data"].to_numpy()
nch = int(shape[0][1]); total = int(length[old].sum())
mms = [np.memmap(src / str(f), dtype=np.float32, mode="r", shape=tuple(int(v) for v in s)) for f, s in zip(m["filenames"], shape)]
out = np.memmap(dst / "memmap_0.npy", dtype=np.float32, mode="w+", shape=(total, nch))
new_start = np.zeros(len(old), dtype=np.int64); pos = 0
for i, o in enumerate(old):
    n = int(length[o]); s = int(start[o])
    out[pos:pos + n] = mms[int(fidx[o])][s:s + n]; new_start[i] = pos; pos += n
out.flush(); del out
assert pos == total
np.savez(dst / "memmap_meta.npz", start=new_start, length=length[old].astype(np.int64), shape=np.array([[total, nch]], dtype=np.int64),
         file_idx=np.zeros(len(old), dtype=np.int64), dtype=m["dtype"], filenames=np.array(["memmap_0.npy"]), meta=m["meta"])
keep["data"] = np.arange(len(old), dtype=np.int64)
keep.to_pickle(dst / "df_memmap.pkl")
for f in ("mean.npy", "std.npy", "lbl_itos.pkl"):
    if (src / f).exists():
        shutil.copy2(src / f, dst / f)
# verification: every 50th record and the first/last ones are identical to the source
chk = np.memmap(dst / "memmap_0.npy", dtype=np.float32, mode="r", shape=(total, nch)); bad = 0
for i in sorted(set(list(range(0, len(old), 50)) + [0, len(old) - 1])):
    o = old[i]; a = mms[int(fidx[o])][int(start[o]):int(start[o]) + int(length[o])]; b = chk[int(new_start[i]):int(new_start[i]) + int(length[o])]
    bad += not np.array_equal(a, b)
print(f"records {len(old)} of {len(df)}, samples {total}, size {total * nch * 4 / 2**30:.2f} GiB, folds {sorted(keep.strat_fold.unique())[:3]}..{sorted(keep.strat_fold.unique())[-2:]}, mismatches in check: {bad}")
sys.exit(1 if bad else 0)
