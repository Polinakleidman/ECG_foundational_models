#!/bin/bash
# Binds the unpacked bundle to the directory it now lives in: absolute paths in the job scripts, in src/, in the
# benchmark code and its configs, in the ECG-CPC config and in the two Python environments are rewritten, and the main
# environment is pointed at the bundled Python 3.12 (envs/py312), so the system Python of this machine is not used.
# Run once after unpacking, again if the directory is moved, and again after unpacking a newer part over it
# (running it more often does no harm):   bash remote/relocate.sh
set -euo pipefail
NEW=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$NEW"
case "$NEW" in *[[:space:]]*) echo "the path '$NEW' contains a space: the job scripts cannot work there, move the directory"; exit 1;; esac
SRC=${BUNDLE_SRC_HOME:-/home/polina.kleidman}      # home directory on the cluster the bundle was built on
OLD=$(cat .bundle_root 2>/dev/null || echo "$NEW")  # location at the previous run of this script
rx() { printf '%s' "$1" | sed 's/[][\\.*^$#]/\\&/g'; }   # escape for a sed pattern
rp() { printf '%s' "$1" | sed 's/[&\\#]/\\&/g'; }        # escape for a sed replacement
T=@@BUNDLE_ROOT@@
SED=(); PAT=(-e "$SRC/")
# 1) the previous location, if the directory has been moved
if [ "$OLD" != "$NEW" ]; then SED+=(-e "s#$(rx "$OLD")#$T#g"); PAT+=(-e "$OLD"); fi
# 2) paths that are already right are set aside, 3) paths of the original cluster are mapped, 4) the token becomes the new path
SED+=(-e "s#$(rx "$NEW")#$T#g"
      -e "s#$(rx "$SRC/myenv")#$T/envs/main#g" -e "s#$(rx "$SRC/fmenv")#$T/envs/fm#g"
      -e "s#$(rx "$SRC/pykeops_build")#$T/.pykeops_build#g" -e "s#$(rx "$SRC/ecg-fm-ood")#$T#g"
      -e "s#$T#$(rp "$NEW")#g")
{ grep -rIlZ "${PAT[@]}" cluster src ecg-fm-benchmarking 2>/dev/null || true
  grep -IlZ "${PAT[@]}" checkpoints/cpc/*.yaml envs/main/pyvenv.cfg envs/main/bin/* envs/fm/bin/* 2>/dev/null || true
} | xargs -0 -r sed -i "${SED[@]}"
if [ -x envs/py312/bin/python3.12 ] && [ -d envs/main/bin ]; then
  ln -sfn "$NEW/envs/py312/bin/python3.12" envs/main/bin/python3
  ln -sfn python3 envs/main/bin/python
  ln -sfn python3 envs/main/bin/python3.12
  sed -i -e "s#^home = .*#home = $(rp "$NEW")/envs/py312/bin#" -e "s#^executable = .*#executable = $(rp "$NEW")/envs/py312/bin/python3.12#" envs/main/pyvenv.cfg
fi
mkdir -p logs outputs .pykeops_build
touch cluster/queue.txt cluster/queue.done cluster/queue.running cluster/queue.finished cluster/queue.failed
echo "$NEW" > .bundle_root
# self-check: the files the jobs read must now name this directory and nothing else
bad=0
for f in cluster/run_bench.sh cluster/eval_bench.sh src/tasks.py ecg-fm-benchmarking/code/main_lite_ecg.py \
         ecg-fm-benchmarking/code/clinical_ts/models/conf/data/ecg_ptbxl.yaml checkpoints/cpc/config_last_11597276_ckpt.yaml; do
  [ -f "$f" ] || continue
  if ! grep -qF -- "$NEW" "$f" || grep -F -- "$SRC/" "$f" | grep -vqF -- "$NEW"; then echo "  not bound to this directory: $f"; bad=1; fi
done
echo "bound to $NEW$([ "$OLD" != "$NEW" ] && echo " (moved from $OLD)")"
[ $bad = 0 ] || { echo "RELOCATION INCOMPLETE"; exit 1; }
