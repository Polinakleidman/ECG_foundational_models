#!/bin/bash
#SBATCH --job-name=analyze
#SBATCH --partition=cscc-cpu-p
#SBATCH --qos=cscc-cpu-qos
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=/home/polina.kleidman/ecg-fm-ood/logs/analyze_%j.out
# CPU post-hoc analysis of every finished run: per-label ECE, bootstrap CI of the macro-AUROC, age/sex subgroups
# (src/analysis.py --auto). Writes <run>/analysis.json; skips runs that already have one unless FORCE=1.
# Then aggregates everything into outputs/analysis.csv (src/collect_analysis.py).
ROOT=/home/polina.kleidman/ecg-fm-ood; cd $ROOT || exit 1
source /home/polina.kleidman/myenv/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
ls -d outputs/*/*_s[0-9]* outputs/xdomain/*/*_s[0-9]* 2>/dev/null | grep -v "/stale_\|/failed_" | while read run; do  # superseded dirs kept for the record
  ls $run/predictions/*/agg/*.npz >/dev/null 2>&1 || continue
  [ -s $run/analysis.json ] && [ -z "${FORCE:-}" ] && continue
  echo "$run"
done | xargs -P 8 -I{} bash -c 'python src/analysis.py {} --auto --n-boot ${NBOOT:-200} > {}/analysis.log 2>&1 && echo "done {}" || echo "FAILED {}"'
python src/collect_analysis.py
echo "EXIT $?"
