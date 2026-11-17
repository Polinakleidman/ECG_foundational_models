#!/bin/bash
#SBATCH --job-name=qrunner
#SBATCH --partition=cscc-cpu-p
#SBATCH --qos=cscc-cpu-qos
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=12:00:00
#SBATCH --output=/home/polina.kleidman/ecg-fm-ood/logs/qrunner_%j.out
# Runs the queue runner on a compute node instead of the login node (the login node's Lustre client hangs since
# 2026-11-04 and the login node gets rebooted, which kills background processes). Resubmits itself before the
# 12 h limit so the queue keeps draining; stop it with: touch cluster/runner.stop && scancel <this job>.
ROOT=/home/polina.kleidman/ecg-fm-ood
cd $ROOT || exit 1
[ -f cluster/runner.stop ] && { echo "runner.stop present, exiting"; exit 0; }
echo "$(date +%F_%T) runner job $SLURM_JOB_ID on $(hostname)" >> logs/queue_runner.log
# Queue the successor *now*, dependent on this job ending for any reason (time limit, scancel, node failure):
# the 2026-11-17 runner died at its 12 h limit without resubmitting and the queue stalled for ~2 h.
sbatch --dependency=afterany:$SLURM_JOB_ID $ROOT/cluster/runner_job.sh >> logs/queue_runner.log 2>&1
timeout 11h bash cluster/queue_runner.sh >> logs/queue_runner.log 2>&1
