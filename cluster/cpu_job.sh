#!/bin/bash
#SBATCH --job-name=cpu
#SBATCH --partition=cscc-cpu-p
#SBATCH --qos=cscc-cpu-qos
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=/home/polina.kleidman/ecg-fm-ood/logs/cpu_%j.out
# Generic CPU job: sbatch cluster/cpu_job.sh python src/prepare_extra.py chagas_strong
ROOT=/home/polina.kleidman/ecg-fm-ood; cd $ROOT || exit 1
source /home/polina.kleidman/myenv/bin/activate
export OMP_NUM_THREADS=8
echo "cpu job: $*"; "$@"; echo "EXIT $?"
