#!/bin/bash
#SBATCH --job-name=xeval
#SBATCH --partition=cscc-gpu-p
#SBATCH --qos=cscc-gpu-qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=/l/users/polina.kleidman/ecg-fm-ood/logs/xeval_%j.out
# Cross-domain evaluation: load the best checkpoint of a finished run (trained on TRAIN_DS) and test it on EVAL_DS.
# Usage: sbatch cluster/eval_bench.sh MODEL TRAIN_DS EVAL_DS EVAL_MODE [SEED]
#   e.g. sbatch cluster/eval_bench.sh s4 harm6_ptbxl harm6_code15 finetuning_linear
# TRAIN_DS and EVAL_DS must have the same label space (harm6_*, chagas_*).
set -uo pipefail
MODEL=$1; TRAIN_DS=$2; EVAL_DS=$3; EVAL_MODE=$4; SEED=${5:-0}
ROOT=/l/users/polina.kleidman/ecg-fm-ood
SRC_RUN=$ROOT/outputs/$EVAL_MODE/${MODEL}_${TRAIN_DS}_s${SEED}
CKPT=$(ls -t $SRC_RUN/outputs/version_*/best_model.ckpt 2>/dev/null | head -1)
[ -s "$CKPT" ] || { echo "no best_model.ckpt under $SRC_RUN"; exit 1; }
RUN=$ROOT/outputs/xdomain/$EVAL_MODE/${MODEL}_${TRAIN_DS}__${EVAL_DS}_s${SEED}
mkdir -p $RUN/outputs $RUN/predictions
echo "xeval: $MODEL trained on $TRAIN_DS -> eval on $EVAL_DS ($EVAL_MODE, seed $SEED); ckpt=$CKPT -> $RUN"
# reuse run_bench.sh's dataset/model argument tables by sourcing its case blocks
export MODEL DATASET=$EVAL_DS
eval "$(sed -n '/^case \$DATASET in/,/^esac/p' $ROOT/cluster/run_bench.sh | sed 's/^case \$DATASET in/case "$DATASET" in/')"
DATASET_DIR=$ROOT/data/proc; CHECKPOINTS_DIR=$ROOT/checkpoints
eval "$(sed -n '/^case \$DATASET in/,/^esac/p' $ROOT/cluster/run_bench.sh)"
eval "$(sed -n '/^case \$MODEL in/,/^esac/p' $ROOT/cluster/run_bench.sh)"
MM=/l/users/polina.kleidman/tools/bin/micromamba; ENV=/l/users/polina.kleidman/envs/lightning3
export MAMBA_ROOT_PREFIX=/l/users/polina.kleidman/tools/mamba
module load nvidia/cuda/12.0 2>/dev/null; export CUDA_PATH=${CUDA_HOME:-/apps/local/nvidia/cuda-12.0}; export PYKEOPS_BUILD_DIR=/l/users/polina.kleidman/tools/pykeops_build
cd $ROOT/ecg-fm-benchmarking/code
$MM run -p $ENV python main_lite.py $D $M \
  --epochs 100 --modality ecg --lr 0.001 --batch-size 64 \
  --finetune --eval-mode $EVAL_MODE --eval-only "$CKPT" \
  --output-path $RUN/outputs --prediction-path $RUN/predictions --export-predictions
echo "EXIT $?"
