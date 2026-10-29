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
MM=/l/users/polina.kleidman/tools/bin/micromamba
ENV=/l/users/polina.kleidman/envs/lightning3
export MAMBA_ROOT_PREFIX=/l/users/polina.kleidman/tools/mamba
cd $ROOT
$MM run -p $ENV python src/prepare_extra.py "$@"
echo DONE
