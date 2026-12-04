#!/bin/bash
# Checks the whole chain (paths, both environments, data, GPU) before the queue is started: two evaluations whose
# results on DANA are known are repeated here and compared.   bash remote/smoke_test.sh [GPU index, default 0]
#   1) ECG-CPC  trained on PTB-XL -> Georgia   (main environment)       DANA: macro-AUROC 0.9683, n = 1037
#   2) ECG-FM   trained on PTB-XL -> CODE-15%  (ECG-FM environment)     DANA: macro-AUROC 0.9704, n = 1361
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export CUDA_VISIBLE_DEVICES=${1:-0}
[ "$(cat "$ROOT/.bundle_root" 2>/dev/null)" = "$ROOT" ] || bash "$ROOT/remote/relocate.sh" || exit 1
mkdir -p "$ROOT/logs"; fail=0
one() {  # MODEL EVAL_DS EXPECTED
  local run=$ROOT/outputs/xdomain/finetuning_linear/${1}_harm6_ptbxl__${2}_s0 log=$ROOT/logs/smoke_${1}.out
  rm -rf "$run"
  echo "=== $1: harm6_ptbxl -> $2 (log $log)"
  bash "$ROOT/cluster/eval_bench.sh" $1 harm6_ptbxl $2 finetuning_linear 0 > "$log" 2>&1
  if ls "$run"/predictions/*/agg/*.npz > /dev/null 2>&1; then
    "$ROOT/envs/main/bin/python" "$ROOT/remote/check_run.py" "$run" $3 || fail=1
  else
    echo "FAILED: no predictions written. Last lines of the log:"; tail -n 15 "$log"; fail=1
  fi
  rm -rf "$run"
}
one cpc harm6_georgia 0.9683
one ecg_fm harm6_code15 0.9704
[ $fail = 0 ] && echo "SMOKE TEST PASSED: start the queue with  bash remote/run_queue.sh 0 1 2 3" || echo "SMOKE TEST FAILED"
exit $fail
