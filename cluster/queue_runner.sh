#!/bin/bash
# Keeps at most MAXJ benchmark jobs in the Slurm queue (QoS cscc-gpu-qos allows 4 submitted jobs per user).
# Reads jobs from cluster/queue.txt (one per line: MODEL DATASET EVAL_MODE [SEED] [EXTRA...]); submitted lines are
# moved to cluster/queue.done. Runs on the login node:  nohup bash cluster/queue_runner.sh > logs/queue_runner.log 2>&1 &
ROOT=/l/users/polina.kleidman/ecg-fm-ood
Q=$ROOT/cluster/queue.txt; DONE=$ROOT/cluster/queue.done; MAXJ=${MAXJ:-4}
touch $Q $DONE
while true; do
  n=$(squeue -u $USER -h -p cscc-gpu-p | wc -l)
  line=$(grep -vE '^\s*(#|$)' $Q | head -1)
  if [ -n "$line" ] && [ "$n" -lt "$MAXJ" ]; then
    set -- $line
    if [ "$1" = "eval" ]; then   # eval MODEL TRAIN_DS EVAL_DS MODE [SEED]  -> cross-domain eval-only
      shift; run=$ROOT/outputs/xdomain/$4/${1}_${2}__${3}_s${5:-0}; script=$ROOT/cluster/eval_bench.sh; name=x_${1}_${3}
    else
      run=$ROOT/outputs/$3/${1}_${2}_s${4:-0}; script=$ROOT/cluster/run_bench.sh; name=${1}_${2}_${3:0:4}
    fi
    if ls $run/predictions/*/agg/*.npz >/dev/null 2>&1; then
      echo "$(date +%H:%M) skip done: $line"
    else
      out=$(sbatch --job-name=$name $script "$@" 2>&1)
      echo "$(date +%H:%M) $out <- $line"
      case "$out" in *Submitted*) ;; *) sleep 120; continue;; esac
    fi
    # pop the first non-comment line
    python3 - "$Q" "$DONE" <<'EOF'
import sys,re
q,d=sys.argv[1],sys.argv[2]; lines=open(q).read().splitlines()
for i,l in enumerate(lines):
    if l.strip() and not l.strip().startswith('#'):
        open(d,'a').write(l+'\n'); del lines[i]; break
open(q,'w').write('\n'.join(lines)+('\n' if lines else ''))
EOF
    continue
  fi
  sleep 120
done
