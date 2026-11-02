#!/bin/bash
#SBATCH --job-name=ecg-preproc
#SBATCH --partition=cscc-cpu-p
#SBATCH --qos=cscc-cpu-qos
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=/l/users/polina.kleidman/ecg-fm-ood/logs/preproc_%j.out
# Usage: sbatch cluster/preprocess.sh [dataset ...]   (default: all)
set -uo pipefail
ROOT=/l/users/polina.kleidman/ecg-fm-ood
source /home/polina.kleidman/myenv/bin/activate  # python 3.12 venv in home (NFS); the Lustre micromamba env hangs since the OST failure
cd $ROOT
python src/preprocess.py --datasets "$@"
echo DONE
