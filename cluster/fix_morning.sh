#!/bin/bash
# runs on the login node under nohup; safe to re-run
cd /l/users/polina.kleidman/ecg-fm-ood || exit 1
export MAMBA_ROOT_PREFIX=/l/users/polina.kleidman/tools/mamba
MM=/l/users/polina.kleidman/tools/bin/micromamba; ENV=/l/users/polina.kleidman/envs/lightning3
echo "== $(date) start"
$MM run -p $ENV python -c "import openpyxl" 2>/dev/null || $MM run -p $ENV pip install -q openpyxl
$MM run -p $ENV python -c "import openpyxl; print('openpyxl', openpyxl.__version__)"
# preprocessing for datasets still missing
todo=""
for d in chapman cpsc2018 cpsc_extra georgia; do [ -f data/proc/$d/memmap_meta.npz ] || todo="$todo $d"; done
if [ -n "$todo" ] && ! squeue -u $USER -h -n preproc | grep -q .; then
  echo "preproc:$todo"; sbatch --mem=64G cluster/preprocess.sh $todo
fi
# ningbo download if incomplete
n=$(ls data/raw/ningbo 2>/dev/null | wc -l); echo "ningbo files: $n"
if [ "$n" -lt 69845 ] && ! squeue -u $USER -h -n dl_data | grep -q .; then sbatch cluster/download_data.sh; fi
# re-queue cpc training runs (prepend so they go first)
for l in "cpc ptbxl_all finetuning_linear" "cpc ptbxl_super finetuning_linear" "cpc harm6_ptbxl finetuning_linear" "cpc acs_chongqing finetuning_linear"; do
  grep -qxF "$l" cluster/queue.txt || sed -i "1i $l" cluster/queue.txt
done
mkdir -p logs/failed
for f in logs/bench_*.out; do grep -q "FileNotFoundError.*path/to/ptb-xl" "$f" && mv "$f" logs/failed/; done
echo "== queue head"; head -6 cluster/queue.txt
echo "== squeue"; squeue -u $USER -h -o "%i %j %t %M %R"
echo "== $(date) done"
