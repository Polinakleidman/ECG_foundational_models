#!/bin/bash
# Weak-label Chagas evaluation (src/chagas_eval.py) of the five models trained and tested with per-crop centring
# (queue_week10b.txt), and of ECG-FM on raw input (offset-invariant by construction).
#   sbatch cluster/cpu_job.sh bash cluster/chagas_center_eval.sh
cd /home/polina.kleidman/ecg-fm-ood || exit 1
for m in cpc ecg_founder s4 net1d ecg_jepa_multiblock; do
  echo "=== $m chagas_code15@center"; python src/chagas_eval.py $m finetuning_linear 0 chagas_code15@center || echo "FAILED $m"
done
echo "=== ecg_fm chagas_code15 (raw)"; python src/chagas_eval.py ecg_fm finetuning_linear 0 chagas_code15 || echo "FAILED ecg_fm"
