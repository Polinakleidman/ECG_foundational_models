#!/bin/bash
# Put the complete copies of Ningbo, CPSC2018 and CPSC-Extra (data/proc_v2, cluster/repreprocess_cinc.sh) in place of the
# incomplete ones and move every run that used the incomplete copies out of the collected tree. Only renames; run once
# on the login node, when no job on these datasets is running or queued:   bash cluster/swap_cinc_v2.sh
set -euo pipefail
ROOT=/home/polina.kleidman/ecg-fm-ood; cd $ROOT
SETS="ningbo cpsc2018 cpsc_extra"
for d in $SETS; do [ -f data/proc_v2/$d/df_memmap.pkl ] || { echo "no complete copy of $d in data/proc_v2"; exit 1; }; done
if squeue -u $USER -h -o %j | grep -E "ningbo|cpsc"; then echo "jobs on these datasets are active"; exit 1; fi
if grep -v '^#' cluster/queue.txt | grep -E "ningbo|cpsc"; then echo "cluster/queue.txt still has lines on these datasets"; exit 1; fi
mkdir -p data/proc_incomplete outputs/stale_incomplete/finetuning_linear outputs/stale_incomplete/xdomain
for d in $SETS; do
  mv data/proc/$d data/proc_incomplete/$d
  mv data/proc_v2/$d data/proc/$d
  n=0
  for r in outputs/finetuning_linear/*_${d}_s[0-9]*; do [ -e "$r" ] && { mv "$r" outputs/stale_incomplete/finetuning_linear/; n=$((n+1)); }; done
  for r in outputs/xdomain/finetuning_linear/*__harm6_${d}_s[0-9]*; do [ -e "$r" ] && { mv "$r" outputs/stale_incomplete/xdomain/; n=$((n+1)); }; done
  echo "$d: complete copy in place, $n run directories moved to outputs/stale_incomplete"
done
