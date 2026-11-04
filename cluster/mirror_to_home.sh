#!/bin/bash
#SBATCH --job-name=mirror_home
#SBATCH --partition=cscc-cpu-p
#SBATCH --qos=cscc-cpu-qos
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=/home/polina.kleidman/mirror_%j.out
# Mirror the project from Lustre (/l/users, OSTs 9/10/12 dead since 2026-10-30 / 11-02, login-node client hangs
# since 11-04) to the NFS home, which has been reliable throughout. Raw data stays on Lustre behind a symlink
# (only needed for preprocessing). Files on dead OSTs are excluded up front: rsync lstat()s every file and a stat on
# such a file blocks forever. lfs find reads only the MDT and is safe. 64G + bwlimit: dirty NFS pages count against the
# job cgroup and an 8G job was OOM-killed after 17 GB. The s4_ptbxl_all_s0 version_2 dir (dead tfevents, rename failed)
# hung rsync despite the exclude list, so it and all tfevents files are excluded by name.
set -uo pipefail
SRC=/l/users/polina.kleidman/ecg-fm-ood
DST=/home/polina.kleidman/ecg-fm-ood
EXC=/home/polina.kleidman/mirror_exclude.txt
mkdir -p $DST
cd $SRC || exit 1
echo "=== OST health"; lfs check osts 2>&1 | grep -v " active"
echo "=== files on dead OSTs (excluded)"
lfs find . --ost 9 --ost 10 --ost 12 -type f 2>/dev/null | sed 's#^\./#/#' > $EXC
wc -l < $EXC
echo "=== rsync $(date +%T)"
rsync -a --info=progress2 --bwlimit=150m --exclude-from=$EXC \
  --exclude=/data/raw --exclude=/data/raw_quarantine --exclude=/ecg-fm-benchmarking.bad --exclude=/outputs/bad_ost \
  --exclude='*.bad' --exclude='__pycache__' --exclude='*.pyc' --exclude=/logs/failed \
  --exclude='events.out.tfevents*' --exclude=/outputs/finetuning_linear/s4_ptbxl_all_s0/outputs/version_2 \
  $SRC/ $DST/
echo "rsync rc=$? $(date +%T)"
ln -sfn $SRC/data/raw $DST/data/raw
ln -sfn $SRC/data/raw_quarantine $DST/data/raw_quarantine 2>/dev/null
echo "=== sizes in home"; du -sh $DST/* 2>/dev/null
echo DONE
