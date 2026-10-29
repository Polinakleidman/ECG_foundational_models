#!/bin/bash
#SBATCH --job-name=ecg-env
#SBATCH --partition=cscc-gpu-p
#SBATCH --qos=gpu-debug-qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:30:00
#SBATCH --output=/l/users/polina.kleidman/ecg-fm-ood/logs/env_%j.out
# Builds the "lightning3" environment from the benchmark's env.yaml with micromamba, then smoke-tests torch+CUDA.
set -uo pipefail
ROOT=/l/users/polina.kleidman/ecg-fm-ood
MM=/l/users/polina.kleidman/tools/bin/micromamba
ENV=/l/users/polina.kleidman/envs/lightning3
export MAMBA_ROOT_PREFIX=/l/users/polina.kleidman/tools/mamba
export PIP_CACHE_DIR=/l/users/polina.kleidman/tools/pipcache
nvidia-smi | head -4
[ -d $ENV ] || $MM create -y -q -p $ENV -c conda-forge python=3.13 pip unzip
$MM run -p $ENV pip install -q --upgrade pip
$MM run -p $ENV pip install -q torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1
$MM run -p $ENV pip install -q -r $ROOT/cluster/requirements-pip.txt 2>&1 | tail -20
$MM run -p $ENV pip install -q gdown
echo "=== smoke test"
$MM run -p $ENV python - <<'EOF'
import torch, lightning, numpy, pandas, wfdb, h5py, hydra, sklearn
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
x = torch.randn(64, 12, 600, device="cuda"); print("gpu matmul ok", (x @ x.transpose(1,2)).shape)
print("lightning", lightning.__version__, "numpy", numpy.__version__, "pandas", pandas.__version__)
EOF
echo "=== ECG-JEPA checkpoint via gdown"
mkdir -p $ROOT/checkpoints/ecg_jepa
[ -s $ROOT/checkpoints/ecg_jepa/multiblock_epoch100.pth ] || $MM run -p $ENV gdown --id 1gMOT4xjQQg0GZkY1iE6NuDzua4ALw00l -O $ROOT/checkpoints/ecg_jepa/multiblock_epoch100.pth
ls -la $ROOT/checkpoints/ecg_jepa
echo "=== import benchmark code"
cd $ROOT/ecg-fm-benchmarking/code && $MM run -p $ENV python -c "import clinical_ts; from clinical_ts.utils.ecg_utils import prepare_data_ptb_xl; print('benchmark import ok')"
echo DONE
