#!/bin/bash
# Stage 3 of the verification: the unpacked tree inside a private mount namespace in which /home is an empty tmpfs, so
# that nothing of the DANA home (data, checkpoints, environments, configs, caches) is reachable: this is what the bundle
# sees on another cluster. Evaluations of all six models and one short training, on CPU.
#   unshare -r -m bash /tmp/pk_bundle/in/verify3.sh
set -u
T=/tmp/pk_bundle/test; cd $T/ecg-fm-ood || exit 1
mount -t tmpfs none /home || { echo "FAIL: cannot hide /home"; exit 1; }
echo "=== $(date +%T) /home hidden: $(ls -A /home | wc -l) entries; DANA home visible: $([ -e /home/polina.kleidman ] && echo YES || echo no)"
rm -rf $T/fakehome3; mkdir -p $T/fakehome3
CLEAN="env -i PATH=/usr/bin:/bin HOME=$T/fakehome3 LANG=C.UTF-8 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 CUDA_VISIBLE_DEVICES="
sed -e 's/sys.exit(0 if torch.cuda.is_available() else 1)/sys.exit(0)/' -e 's/--export-predictions$/--export-predictions --gpus 0/' cluster/eval_bench.sh > $T/eval_cpu.sh
sed -e 's/sys.exit(0 if torch.cuda.is_available() else 1)/sys.exit(0)/' cluster/run_bench.sh > $T/run_cpu.sh
one() {  # MODEL EVAL_DS REFERENCE
  local run=outputs/xdomain/finetuning_linear/${1}_harm6_ptbxl__${2}_s0 log=$T/e3_${1}.out
  rm -rf "$run"; local t0=$(date +%s) msg
  $CLEAN bash $T/eval_cpu.sh $1 harm6_ptbxl $2 finetuning_linear 0 > "$log" 2>&1
  msg="--- eval $1 -> $2: $(( $(date +%s) - t0 )) s, $(grep -a '^EXIT' "$log" | tail -1)"
  if ls "$run"/predictions/*/agg/*.npz > /dev/null 2>&1; then
    echo "$msg  $($CLEAN envs/main/bin/python remote/check_run.py "$run" $3 2>&1 | tail -1)"
  else
    echo "$msg  FAILED: no predictions"; grep -a -i "Error\|No such file" "$log" | grep -v "nvrtc\|cauchy\|NVML" | tail -3 | cut -c1-300
  fi
  rm -rf "$run"
}
( one ecg_fm harm6_code15 0.9704 ) &
one cpc harm6_georgia 0.9683
one s4 harm6_georgia 0.9707
one net1d harm6_georgia 0.9662
one ecg_founder harm6_georgia 0.9760
one ecg_jepa_multiblock harm6_georgia 0.9741
echo "=== $(date +%T) one-epoch training on CPU (Net-1D, Chongqing ACS), seed 9 so that no real run is touched"
run=outputs/finetuning_linear/net1d_acs_chongqing_s9; rm -rf $run; t0=$(date +%s)
$CLEAN bash $T/run_cpu.sh net1d acs_chongqing finetuning_linear 9 --epochs 1 --gpus 0 > $T/e3_train.out 2>&1
echo "--- train: $(( $(date +%s) - t0 )) s, $(grep -a '^EXIT' $T/e3_train.out | tail -1); files: $(ls $run/outputs/version_*/ 2>/dev/null | tr '\n' ' ')"
if ls $run/predictions/*/agg/*.npz > /dev/null 2>&1; then $CLEAN envs/main/bin/python remote/check_run.py $run; else echo "FAILED: no predictions"; tail -n 25 $T/e3_train.out | cut -c1-300; fi
rm -rf $run
wait
echo "=== $(date +%T) files created under the hidden /home during the runs: $(find /home -mindepth 1 | wc -l)"
echo "=== $(date +%T) VERIFY3_DONE"
