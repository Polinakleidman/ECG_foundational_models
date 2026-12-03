#!/bin/bash
#SBATCH --job-name=xeval
#SBATCH --partition=cscc-gpu-p
#SBATCH --qos=cscc-gpu-qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=/home/polina.kleidman/ecg-fm-ood/logs/xeval_%j.out
# Cross-domain evaluation: load the best checkpoint of a finished run (trained on TRAIN_DS) and test it on EVAL_DS.
# Usage: sbatch cluster/eval_bench.sh MODEL TRAIN_DS EVAL_DS EVAL_MODE [SEED] [--label-ratio N]
#   e.g. sbatch cluster/eval_bench.sh s4 harm6_ptbxl harm6_code15 finetuning_linear
# TRAIN_DS and EVAL_DS must have the same label space (harm6_*, chagas_*).
set -uo pipefail
MODEL=$1; TRAIN_DS=$2; EVAL_DS=$3; EVAL_MODE=$4; SEED=${5:-0}; shift 5 2>/dev/null || shift $#
EXTRA="$*"; TAG=""
[[ "$EXTRA" == *--label-ratio* ]] && TAG="_r$(echo "$EXTRA" | sed -E "s/.*--label-ratio[= ]([0-9.]+).*/\1/")"  # see run_bench.sh
ROOT=/home/polina.kleidman/ecg-fm-ood
SRC_RUN=$ROOT/outputs/$EVAL_MODE/${MODEL}_${TRAIN_DS}_s${SEED}${TAG}
CKPT=$(ls -t $SRC_RUN/outputs/version_*/best_model.ckpt 2>/dev/null | head -1)
[ -s "$CKPT" ] || { echo "no best_model.ckpt under $SRC_RUN"; exit 1; }
RUN=$ROOT/outputs/xdomain/$EVAL_MODE/${MODEL}_${TRAIN_DS}__${EVAL_DS}_s${SEED}${TAG}
mkdir -p $RUN/outputs $RUN/predictions
echo "xeval: $MODEL trained on $TRAIN_DS -> eval on $EVAL_DS ($EVAL_MODE, seed $SEED); ckpt=$CKPT -> $RUN"
# reuse run_bench.sh's dataset/model argument tables by sourcing its case blocks
DATASET_DIR=$ROOT/data/proc; CHECKPOINTS_DIR=$ROOT/checkpoints
# EVAL_DS may carry "@<spec>": an evaluation-time input transform (src/input_tfm.py), e.g. harm6_code15@match.
# The transform needs the statistics of the training dataset -> INPUT_TFM_SRC = its preprocessed folder.
if [[ "$EVAL_DS" == *@* ]]; then
  DATASET=${TRAIN_DS%%@*}; eval "$(sed -n '/^case \$DATASET in/,/^esac/p' $ROOT/cluster/run_bench.sh)"
  export INPUT_TFM=${EVAL_DS#*@}; export INPUT_TFM_SRC=$(echo "$D" | sed -E 's/.*--data ([^ ]+).*/\1/')
  echo "input transform: $INPUT_TFM (source stats: $INPUT_TFM_SRC)"
fi
DATASET=${EVAL_DS%%@*}
eval "$(sed -n '/^case \$DATASET in/,/^esac/p' $ROOT/cluster/run_bench.sh)"
eval "$(sed -n '/^case \$MODEL in/,/^esac/p' $ROOT/cluster/run_bench.sh)"
source /home/polina.kleidman/myenv/bin/activate  # python 3.12 venv in home (NFS); the Lustre micromamba env hangs since the OST failure
[ "$MODEL" = ecg_fm ] && { deactivate; export PATH=/home/polina.kleidman/fmenv/bin:$PATH; echo "env: fmenv ($(python -V 2>&1))"; }  # ECG-FM needs fairseq-signals (Python 3.9 env, cluster/make_fmenv.sh)
module load nvidia/cuda/12.0 2>/dev/null; export CUDA_PATH=${CUDA_HOME:-/apps/local/nvidia/cuda-12.0}; export PYKEOPS_BUILD_DIR=/home/polina.kleidman/pykeops_build; export S4_CAUCHY=naive
cd $ROOT/ecg-fm-benchmarking/code
echo "host: $(hostname)"
if ! python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then  # broken-GPU-node guard, see run_bench.sh
  echo "NO_CUDA on $(hostname): re-queueing"; echo "$(hostname)" >> $ROOT/cluster/bad_nodes.txt
  rm -rf $RUN; echo "eval $MODEL $TRAIN_DS $EVAL_DS $EVAL_MODE $SEED $EXTRA" >> $ROOT/cluster/queue.txt; exit 2
fi
python main_lite.py $D $M \
  --epochs 100 --modality ecg --lr 0.001 --batch-size 64 \
  --finetune --eval-mode $EVAL_MODE --eval-only "$CKPT" \
  --output-path $RUN/outputs --prediction-path $RUN/predictions --export-predictions
echo "EXIT $?"
