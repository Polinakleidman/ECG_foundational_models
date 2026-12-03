#!/bin/bash
#SBATCH --job-name=preproc_v2
#SBATCH --partition=cscc-cpu-p
#SBATCH --qos=cscc-cpu-qos
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=/home/polina.kleidman/ecg-fm-ood/logs/preproc_v2_%j.out
# Preprocess the checksum-verified copies (data/raw_home, cluster/redownload_cinc.sh) of Ningbo, CPSC2018 and CPSC-Extra
# into data/proc_v2/<name> and compare them with the copies used so far (data/proc/<name>): records, folds, label classes.
# Nothing is swapped here; the old directories stay in place until the re-run is queued.
#   sbatch --dependency=afterok:<download job> cluster/repreprocess_cinc.sh [name ...]
set -uo pipefail
ROOT=/home/polina.kleidman/ecg-fm-ood
source /home/polina.kleidman/myenv/bin/activate
cd $ROOT
[ $# -eq 0 ] && set -- ningbo cpsc2018 cpsc_extra
for d in "$@"; do
  echo "raw $d: $(ls data/raw_home/$d | grep -c '\.hea$') headers, $(ls data/raw_home/$d | grep -c '\.mat$') signal files, unverified $(wc -l < data/raw_home/$d.bad)"
done
LOG=$ROOT/logs/preproc_v2_full_${SLURM_JOB_ID:-manual}.log
python src/preprocess.py --raw $ROOT/data/raw_home --out $ROOT/data/proc_v2 --datasets "$@" > $LOG 2>&1; echo "preprocess rc=$?  (full log: $LOG)"
grep -a "^\[" $LOG; grep -a -A12 "Traceback" $LOG | head -40
echo "skipped as unreadable: $(grep -a -c "is corrupt" $LOG); skipped for NaNs: $(grep -a -c "contains nans" $LOG)"
python - "$@" <<'PY'
import pickle, sys
from pathlib import Path
import numpy as np, pandas as pd
root = Path("/home/polina.kleidman/ecg-fm-ood/data")
for name in sys.argv[1:]:
    for tag in ("proc", "proc_v2"):
        d = root / tag / name
        if not (d / "df_memmap.pkl").exists():
            print(f"{tag}/{name}: missing"); continue
        df = pd.read_pickle(d / "df_memmap.pkl"); mx = df.strat_fold.max()
        out = [f"{tag}/{name}: n={len(df)} test={(df.strat_fold == mx).sum()} val={(df.strat_fold == mx - 1).sum()} train={(df.strat_fold < mx - 1).sum()}"]
        for f in sorted(d.glob("lbl_itos*.pkl")):
            li = pickle.load(open(f, "rb"))
            if isinstance(li, dict):
                out.append(f"{f.name}: " + ", ".join(f"{k}={len(v)}" for k, v in li.items()))
            else:
                out.append(f"{f.name}: {len(li)} classes")
        print(" | ".join(out), flush=True)
        if tag == "proc_v2":
            li = pickle.load(open(sorted(d.glob("lbl_itos*.pkl"))[0], "rb"))
            old = pickle.load(open(sorted((root / "proc" / name).glob("lbl_itos*.pkl"))[0], "rb"))
            for k in (li if isinstance(li, dict) else {}):
                a, b = set(map(str, old.get(k, []))), set(map(str, li[k]))
                if a != b:
                    print(f"   {k}: only in complete copy {sorted(b - a)}; only in old copy {sorted(a - b)}")
PY
echo DONE
