#!/bin/bash
#SBATCH --job-name=ecg-env
#SBATCH --partition=cscc-gpu-p
#SBATCH --qos=cscc-gpu-qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:30:00
#SBATCH --output=/l/users/polina.kleidman/ecg-fm-ood/logs/env_%j.out
# Builds the Python environment for the benchmark with micromamba and smoke-tests torch+CUDA.
#   sbatch cluster/make_env.sh                 -> env at $ENV (default below)
#   ENV=/l/users/polina.kleidman/envs/lightning3b sbatch --export=ALL,ENV cluster/make_env.sh
# Everything new (micromamba, package cache, env) is placed in directories pinned to one healthy Lustre OST
# (lfs setstripe -o $OST) because OST0009/OST000a hang since 2026-10-30; files striped there block on read.
set -uo pipefail
ROOT=/l/users/polina.kleidman/ecg-fm-ood
TOOLS=${TOOLS:-/l/users/polina.kleidman/tools2}
ENV=${ENV:-/l/users/polina.kleidman/envs/lightning3b}
OST=${OST:-36}
MM=$TOOLS/bin/micromamba
export MAMBA_ROOT_PREFIX=$TOOLS/mamba
export PIP_CACHE_DIR=$TOOLS/pipcache
pin() { mkdir -p "$1" && lfs setstripe -o $OST "$1" 2>/dev/null || true; }
pin $TOOLS; pin $TOOLS/bin; pin $MAMBA_ROOT_PREFIX; pin $PIP_CACHE_DIR; pin $(dirname $ENV); pin $ENV
echo "=== micromamba"
if [ ! -x $MM ]; then
  cd $TOOLS && curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj bin/micromamba
fi
$MM --version
echo "=== create env $ENV"
[ -x $ENV/bin/python ] || $MM create -y -q -p $ENV -c conda-forge python=3.13 pip unzip
$MM run -p $ENV pip install -q --upgrade pip
$MM run -p $ENV pip install -q torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1
$MM run -p $ENV pip install -q -r $ROOT/cluster/requirements-pip.txt
# post-install fixes found on 2026-10-29: fastai needs pkg_resources (setuptools<80); S4 cauchy kernel (pykeops);
# label xlsx files (openpyxl); ECG-JEPA checkpoint download (gdown)
$MM run -p $ENV pip install -q "setuptools<80" pykeops==2.3 keopscore==2.3 openpyxl gdown
echo "=== smoke test"
$MM run -p $ENV python - <<'EOF'
import torch, lightning, numpy, pandas, wfdb, h5py, hydra, sklearn, openpyxl, pkg_resources
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
x = torch.randn(64, 12, 600, device="cuda"); print("gpu matmul ok", (x @ x.transpose(1,2)).shape)
print("lightning", lightning.__version__, "numpy", numpy.__version__, "pandas", pandas.__version__)
EOF
echo "=== ECG-JEPA checkpoint via gdown"
mkdir -p $ROOT/checkpoints/ecg_jepa
[ -s $ROOT/checkpoints/ecg_jepa/multiblock_epoch100.pth ] || $MM run -p $ENV gdown 1gMOT4xjQQg0GZkY1iE6NuDzua4ALw00l -O $ROOT/checkpoints/ecg_jepa/multiblock_epoch100.pth
ls -la $ROOT/checkpoints/ecg_jepa
echo "=== fresh clone of the benchmark code (pinned)"
if [ ! -d $ROOT/ecg-fm-benchmarking.new ]; then
  pin $ROOT/ecg-fm-benchmarking.new
  git clone -q https://github.com/AI4HealthUOL/ecg-fm-benchmarking $ROOT/ecg-fm-benchmarking.new
fi
cd $ROOT/ecg-fm-benchmarking.new/code && $MM run -p $ENV python -c "import clinical_ts; from clinical_ts.utils.ecg_utils import prepare_data_ptb_xl; print('benchmark import ok')"
echo DONE
