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
MM=/l/users/polina.kleidman/tools/bin/micromamba
ENV=/l/users/polina.kleidman/envs/lightning3
export MAMBA_ROOT_PREFIX=/l/users/polina.kleidman/tools/mamba
cd $ROOT
$MM run -p $ENV python src/preprocess.py --datasets "$@"
echo DONE
