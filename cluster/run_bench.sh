#!/bin/bash
#SBATCH --job-name=bench
#SBATCH --partition=cscc-gpu-p
#SBATCH --qos=cscc-gpu-qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=/home/polina.kleidman/ecg-fm-ood/logs/bench_%j.out
# One benchmark run. Usage:
#   sbatch cluster/run_bench.sh MODEL DATASET EVAL_MODE [SEED] [EXTRA ARGS...]
# MODEL: s4 net1d cpc ecg_founder ecg_jepa_multiblock st_mem merl_resnet ecgfm_ked hubert_ecg_base
# DATASET: ptbxl_all ptbxl_sub ptbxl_super ptb chapman ningbo sph cpsc2018 cpsc_extra georgia code15_diag code_test
# EVAL_MODE: finetuning_linear frozen linear
# Mirrors upstream run.sh (same hyperparameters: lr 1e-3, batch 64, 100 epochs).
set -uo pipefail
MODEL=$1; DATASET=$2; EVAL_MODE=$3; SEED=${4:-0}; shift 4 2>/dev/null || shift $#
EXTRA="$*"; ORIG_EXTRA="$EXTRA"
# "DATASET@<spec>" (e.g. chagas_code15@center): train, validate and test with the input transform <spec> (src/input_tfm.py);
# the run dir keeps the full name, the dataset tables below use the name without the suffix.
DS_FULL=$DATASET
if [[ "$DATASET" == *@* ]]; then export INPUT_TFM=${DATASET#*@}; DATASET=${DATASET%%@*}; fi
# Label efficiency: "--label-ratio N" (percent) is not an upstream flag; it becomes env LABEL_RATIO (read by src/tasks.py,
# extra tasks only) and a run-dir suffix _rN so that runs at different ratios do not collide.
TAG=""; export LABEL_RATIO=100
if [[ "$EXTRA" == *--label-ratio* ]]; then
  export LABEL_RATIO=$(echo "$EXTRA" | sed -E "s/.*--label-ratio[= ]([0-9.]+).*/\1/"); TAG="_r${LABEL_RATIO}"
  EXTRA=$(echo "$EXTRA" | sed -E "s/--label-ratio[= ][0-9.]+//")
fi

ROOT=/home/polina.kleidman/ecg-fm-ood
BASE_DIR=$ROOT/ecg-fm-benchmarking
CHECKPOINTS_DIR=$ROOT/checkpoints
DATASET_DIR=$ROOT/data/proc
source /home/polina.kleidman/myenv/bin/activate  # python 3.12 venv in home (NFS); the Lustre micromamba env hangs since the OST failure
[ "$MODEL" = ecg_fm ] && { deactivate; export PATH=/home/polina.kleidman/fmenv/bin:$PATH; echo "env: fmenv ($(python -V 2>&1))"; }  # ECG-FM needs fairseq-signals (Python 3.9 env, cluster/make_fmenv.sh)
export PYTHONHASHSEED=$SEED
# CUDA toolkit for pykeops (S4 cauchy kernel) runtime compilation
module load nvidia/cuda/12.0 2>/dev/null; export CUDA_PATH=${CUDA_HOME:-/apps/local/nvidia/cuda/12.0}; export PYKEOPS_BUILD_DIR=/home/polina.kleidman/pykeops_build; export S4_CAUCHY=naive; mkdir -p $PYKEOPS_BUILD_DIR

RUN=$ROOT/outputs/$EVAL_MODE/${MODEL}_${DS_FULL}_s${SEED}${TAG}
mkdir -p $RUN/outputs $RUN/predictions
# Guard against nodes whose GPU driver is broken (2026-11-06: four jobs died with "No supported gpu backend found!"):
# remember the node, put the line back into the queue (the runner excludes nodes listed in cluster/bad_nodes.txt), exit.
echo "host: $(hostname)"
if ! python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
  echo "NO_CUDA on $(hostname): re-queueing"; echo "$(hostname)" >> $ROOT/cluster/bad_nodes.txt
  rm -rf $RUN; echo "$MODEL $DS_FULL $EVAL_MODE $SEED $ORIG_EXTRA" >> $ROOT/cluster/queue.txt; exit 2
fi
echo "run: $MODEL $DS_FULL $EVAL_MODE seed=$SEED extra=[$ORIG_EXTRA] -> $RUN"

case $DATASET in
  ptb)         D="--data $DATASET_DIR/ptb --fs-data 1000 --finetune-dataset ptb";;
  ningbo)      D="--data $DATASET_DIR/ningbo --fs-data 500 --finetune-dataset ningbo";;
  cpsc2018)    D="--data $DATASET_DIR/cpsc2018 --fs-data 500 --finetune-dataset cpsc2018";;
  cpsc_extra)  D="--data $DATASET_DIR/cpsc_extra --fs-data 500 --finetune-dataset cpsc_extra";;
  georgia)     D="--data $DATASET_DIR/georgia --fs-data 500 --finetune-dataset georgia";;
  chapman)     D="--data $DATASET_DIR/chapman --fs-data 500 --finetune-dataset chapman";;
  sph)         D="--data $DATASET_DIR/sph --fs-data 500 --finetune-dataset sph";;
  code15_diag) D="--data $DATASET_DIR/code15 --fs-data 400 --finetune-dataset code15_diag";;
  code_test)   D="--data $DATASET_DIR/code_test --fs-data 400 --finetune-dataset code_test";;
  ptbxl_super) D="--data $DATASET_DIR/ptb-xl/records500 --fs-data 500 --finetune-dataset ptbxl_super";;
  ptbxl_sub)   D="--data $DATASET_DIR/ptb-xl/records500 --fs-data 500 --finetune-dataset ptbxl_sub";;
  ptbxl_all)   D="--data $DATASET_DIR/ptb-xl/records500 --fs-data 500 --finetune-dataset ptbxl_all";;
  harm6_ptbxl|chagas_ptbxl) D="--data $DATASET_DIR/ptb-xl/records500 --fs-data 500 --finetune-dataset $DATASET";;
  harm6_code15|harm6_code15all|chagas_code15|chagas_code15_7s) D="--data $DATASET_DIR/code15 --fs-data 400 --finetune-dataset $DATASET";;
  harm6_code_test|harm6_code_testall) D="--data $DATASET_DIR/code_test --fs-data 400 --finetune-dataset $DATASET";;
  harm6_chapman|harm6_sph|harm6_cpsc2018|harm6_cpsc_extra|harm6_georgia|harm6_ningbo)
               D="--data $DATASET_DIR/${DATASET#harm6_} --fs-data 500 --finetune-dataset $DATASET";;
  chagas_samitrop) D="--data $DATASET_DIR/samitrop --fs-data 400 --finetune-dataset $DATASET";;
  chagas_strong) D="--data $DATASET_DIR/chagas_strong --fs-data 400 --finetune-dataset $DATASET";;
  acs_chongqing) D="--data $DATASET_DIR/chongqing --fs-data 500 --finetune-dataset $DATASET";;
  *) echo "unknown dataset $DATASET"; exit 1;;
esac
if [ -n "${INPUT_TFM:-}" ] && [ -z "${INPUT_TFM_SRC:-}" ]; then  # training with a transform: its own statistics are the reference
  export INPUT_TFM_SRC=$(echo "$D" | sed -E 's/.*--data ([^ ]+).*/\1/'); echo "input transform (train + eval): $INPUT_TFM"
fi

case $MODEL in
  ecg_founder)         M="--architecture ecg_founder --input-size 2.5 --fs-model 500 --input-channels 12 --pretrained $CHECKPOINTS_DIR/ecg_founder/12_lead_ECGFounder.pth";;
  ecg_jepa_multiblock) M="--architecture ecg_jepa --input-size 10 --fs-model 250 --input-channels 8 --pretrained $CHECKPOINTS_DIR/ecg_jepa/multiblock_epoch100.pth";;
  st_mem)              M="--architecture st_mem --input-size 2.4 --fs-model 250 --input-channels 12 --pretrained $CHECKPOINTS_DIR/st_mem/st_mem_vit_base_full.pth";;
  merl_resnet)         M="--architecture merl --merl-backbone resnet --input-size 2.5 --fs-model 500 --input-channels 12 --pretrained $CHECKPOINTS_DIR/merl/res18_best_encoder.pth";;
  ecgfm_ked)           M="--architecture ecgfm_ked --input-size 10 --fs-model 500 --input-channels 12 --pretrained $CHECKPOINTS_DIR/ecgfm_ked/best_valid_all_increase_with_augment_epoch_3.pt";;
  s4)                  M="--architecture s4 --input-size 2.5 --fs-model 100 --input-channels 12 --s4-n 8 --s4-h 512 --s4-layers 4 --precision 32";;
  net1d)               M="--architecture net1d --input-size 2.5 --fs-model 500 --input-channels 12";;
  cpc)                 M="--architecture cpc --input-size 2.5 --fs-model 240 --input-channels 12 --precision 32 --pretrained $CHECKPOINTS_DIR/cpc/config_last_11597276_ckpt.yaml";;
  ecg_fm)              M="--architecture ecg_fm --input-size 5 --fs-model 500 --input-channels 12 --pretrained $CHECKPOINTS_DIR/ecg_fm/mimic_iv_ecg_physionet_pretrained.pt";;
  hubert_ecg_base)     M="--architecture hubert_ecg --input-size 5 --fs-model 100 --input-channels 12 --pretrained $CHECKPOINTS_DIR/hubert_ecg/hubert_ecg_base.safetensors";;
  *) echo "unknown model $MODEL"; exit 1;;
esac

cd $BASE_DIR/code
# WRAP (optional, via sbatch --export=ALL,WRAP=...) prefixes the python command, e.g. strace for hang debugging
${WRAP:-} python main_lite.py $D $M \
  --epochs 100 --modality ecg --lr 0.001 --batch-size 64 \
  --finetune --eval-mode $EVAL_MODE \
  --output-path $RUN/outputs --prediction-path $RUN/predictions --export-predictions $EXTRA
rc=$?; echo "EXIT $rc"
# last.ckpt (last epoch) is never read again: evaluations load best_model.ckpt and runs are not resumed. Drop it once the
# test predictions are exported; 62 GB of these files filled the home quota on 2026-12-03. Kept for the ACS runs, where
# the best-validation checkpoint can be a very early epoch and the last epoch is a useful comparison.
if [ $rc -eq 0 ] && ls $RUN/predictions/*/agg/*.npz >/dev/null 2>&1 && [ "$DATASET" != acs_chongqing ]; then
  rm -f $RUN/outputs/version_*/last.ckpt
fi
