#!/bin/bash
# Keeps at most MAXJ benchmark jobs in the Slurm GPU queue (QoS cscc-gpu-qos: 4 submitted / 2 running per user).
# Reads cluster/queue.txt, one job per line:
#   MODEL DATASET EVAL_MODE [SEED]                 -> cluster/run_bench.sh   (training run)
#   eval MODEL TRAIN_DS EVAL_DS EVAL_MODE [SEED]   -> cluster/eval_bench.sh  (cross-domain eval-only)
# Either may end with extra args, e.g. --epochs 50 or --label-ratio 10 (the latter adds the _r10 run-dir suffix).
# The first *eligible* line is submitted and moved to cluster/queue.done. A line is eligible when its
# preprocessed data exists and, for eval lines, the source run has finished (test predictions exported). Finished runs are skipped.
# Run on the login node:  setsid nohup bash cluster/queue_runner.sh >> logs/queue_runner.log 2>&1 < /dev/null &
ROOT=/home/polina.kleidman/ecg-fm-ood
Q=$ROOT/cluster/queue.txt; DONE=$ROOT/cluster/queue.done; MAXJ=${MAXJ:-4}
touch $Q $DONE
while true; do
  # no submissions while the home directory cannot be written (quota): jobs would die at start and the queue would be lost
  if ! ( echo ok > $ROOT/cluster/.wtest ) 2>/dev/null; then sleep 300; continue; fi
  n=$(squeue -u $USER -h -p cscc-gpu-p | wc -l)
  if [ "$n" -lt "$MAXJ" ]; then
    # python picks the first eligible line, prints "<idx>|<status>|<line>" (status: run|eval|done)
    sel=$(python3 - "$Q" "$ROOT" <<'EOF'
import sys, glob, os
q, root = sys.argv[1], sys.argv[2]
DATA = {"ptb": "ptb", "ningbo": "ningbo", "cpsc2018": "cpsc2018", "cpsc_extra": "cpsc_extra", "georgia": "georgia",
        "chapman": "chapman", "sph": "sph", "code15_diag": "code15", "code_test": "code_test",
        "ptbxl_super": "ptb-xl/records500", "ptbxl_sub": "ptb-xl/records500", "ptbxl_all": "ptb-xl/records500",
        "harm6_ptbxl": "ptb-xl/records500", "chagas_ptbxl": "ptb-xl/records500", "harm6_code15": "code15",
        "chagas_code15": "code15", "chagas_code15_7s": "code15", "chagas_strong": "chagas_strong", "harm6_code15all": "code15", "harm6_code_test": "code_test", "harm6_code_testall": "code_test", "chagas_samitrop": "samitrop", "acs_chongqing": "chongqing"}
for d in ["chapman", "sph", "cpsc2018", "cpsc_extra", "georgia", "ningbo"]:
    DATA["harm6_" + d] = d
def tag(t):
    return f"_r{t[t.index('--label-ratio') + 1]}" if "--label-ratio" in t else ""
def data_ok(ds):
    ds = ds.split("@")[0]  # "@<spec>" = evaluation-time input transform on the same data
    return os.path.exists(os.path.join(root, "data/proc", DATA.get(ds, "MISSING"), "memmap_meta.npz"))
lines = open(q).read().splitlines()
for i, l in enumerate(lines):
    t = l.split()
    if not t or t[0].startswith("#"):
        continue
    if t[0] == "eval":
        _, m, tr, ev, mode = t[:5]; seed = t[5] if len(t) > 5 else "0"
        run = f"{root}/outputs/xdomain/{mode}/{m}_{tr}__{ev}_s{seed}{tag(t)}"
        src = f"{root}/outputs/{mode}/{m}_{tr}_s{seed}{tag(t)}"
        if glob.glob(run + "/predictions/*/agg/*.npz"):
            print(f"{i}|done|{l}"); break
        if glob.glob(src + "/predictions/*/agg/*.npz") and data_ok(ev):  # source training finished (not just a mid-training best_model.ckpt)
            print(f"{i}|eval|{l}"); break
    else:
        m, ds, mode = t[:3]; seed = t[3] if len(t) > 3 else "0"
        run = f"{root}/outputs/{mode}/{m}_{ds}_s{seed}{tag(t)}"
        if glob.glob(run + "/predictions/*/agg/*.npz"):
            print(f"{i}|done|{l}"); break
        if data_ok(ds):
            print(f"{i}|run|{l}"); break
EOF
)
    if [ -n "$sel" ]; then
      idx=${sel%%|*}; rest=${sel#*|}; status=${rest%%|*}; line=${rest#*|}
      set -- $line
      EXC=""; [ -s $ROOT/cluster/bad_nodes.txt ] && EXC="--exclude=$(sort -u $ROOT/cluster/bad_nodes.txt | paste -sd,)"  # nodes with a broken GPU driver, or with a slow home mount (gpu-55, 2026-12-04)
      # Time limits below the script defaults (12 h training, 4 h evaluation): when the partition is full, short jobs are
      # backfilled into gaps. Evaluations take 5-15 min; trainings take up to 2 h except ECG-JEPA, Ningbo and Chagas.
      case $status in
        done) echo "$(date +%H:%M) skip done: $line";;
        eval) shift; out=$(sbatch $EXC --time=01:30:00 --job-name=x_${1}_${3} $ROOT/cluster/eval_bench.sh "$@" 2>&1); echo "$(date +%H:%M) $out <- $line";;
        run)  case "$1:$2" in ecg_jepa_multiblock:*|*:ningbo*|*:chagas*) TL="";; *) TL="--time=04:00:00";; esac
              out=$(sbatch $EXC $TL --job-name=${1}_${2}_${3:0:4} $ROOT/cluster/run_bench.sh "$@" 2>&1); echo "$(date +%H:%M) $out <- $line";;
      esac
      case "$status:$out" in run:*Submitted*|eval:*Submitted*|done:*)
        python3 - "$Q" "$DONE" "$idx" <<'EOF'
import os, sys
q, d, i = sys.argv[1], sys.argv[2], int(sys.argv[3])
lines = open(q).read().splitlines()
with open(d, "a") as f:
    f.write(lines[i] + "\n")
del lines[i]
# atomic update: on 2026-12-03 the home quota filled up, open(q, "w") truncated the queue and the write failed -> 82 lines lost
with open(q + ".tmp", "w") as f:
    f.write("\n".join(lines) + ("\n" if lines else "")); f.flush(); os.fsync(f.fileno())
os.replace(q + ".tmp", q)
EOF
        continue;;
      esac
    fi
  fi
  sleep 120
done
