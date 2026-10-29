#!/bin/bash
# Submit a grid of benchmark runs. Usage:
#   bash cluster/sweep.sh "s4 cpc ecg_founder" "ptbxl_all chapman" "finetuning_linear frozen" [SEED]
# Skips combinations whose output dir already contains a finished run marker.
MODELS=$1; DATASETS=$2; MODES=$3; SEED=${4:-0}
ROOT=/l/users/polina.kleidman/ecg-fm-ood
for mode in $MODES; do for ds in $DATASETS; do for m in $MODELS; do
  run=$ROOT/outputs/$mode/${m}_${ds}_s${SEED}
  if ls $run/predictions/*/agg/*.npz >/dev/null 2>&1; then echo "skip (done): $m $ds $mode"; continue; fi
  sbatch --job-name=${m}_${ds}_${mode:0:4} $ROOT/cluster/run_bench.sh $m $ds $mode $SEED
done; done; done
squeue -u $USER -h -o "%i %j %t %M %R"
