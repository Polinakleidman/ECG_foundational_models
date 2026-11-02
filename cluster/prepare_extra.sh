#!/bin/bash
#SBATCH --job-name=ecg-prep-extra
#SBATCH --partition=cscc-cpu-p
#SBATCH --qos=cscc-cpu-qos
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=/l/users/polina.kleidman/ecg-fm-ood/logs/prepextra_%j.out
# Usage: sbatch cluster/prepare_extra.sh [samitrop] [chongqing]
set -uo pipefail
ROOT=/l/users/polina.kleidman/ecg-fm-ood
source /home/polina.kleidman/myenv/bin/activate  # python 3.12 venv in home (NFS); the Lustre micromamba env hangs since the OST failure
cd $ROOT
python src/prepare_extra.py "$@"
echo DONE
