#!/bin/bash
#SBATCH --job-name=maint
#SBATCH --partition=cscc-cpu-p
#SBATCH --qos=cscc-cpu-qos
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/l/users/polina.kleidman/ecg-fm-ood/logs/maint_%j.out
# Maintenance on a compute node (login node overloaded): env fix, resubmits, results collection.
cd /l/users/polina.kleidman/ecg-fm-ood || exit 1
bash cluster/fix_morning.sh
source /home/polina.kleidman/myenv/bin/activate  # python 3.12 venv in home (NFS); the Lustre micromamba env hangs since the OST failure
echo "== collect"
python src/collect.py 2>&1 | grep -v Warning > logs/collect.log
cat logs/collect.log
echo "== maint done"
