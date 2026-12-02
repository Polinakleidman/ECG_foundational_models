#!/bin/bash
#SBATCH --job-name=fmenv
#SBATCH --partition=cscc-cpu-p
#SBATCH --qos=cscc-cpu-qos
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=/home/polina.kleidman/ecg-fm-ood/logs/fmenv_%j.out
# Second environment, only for ECG-FM: Python 3.9 + the pinned package list of upstream ecg_fm_env.yaml
# (fairseq-signals 1.0.0a0+571a124 does not build against the Python 3.12 of ~/myenv). Everything lives in the home
# directory (NFS): micromamba in ~/tools, the env in ~/fmenv. No admin rights needed.
#   sbatch cluster/make_fmenv.sh
set -uo pipefail
ROOT=/home/polina.kleidman/ecg-fm-ood
TOOLS=/home/polina.kleidman/tools; ENV=/home/polina.kleidman/fmenv
MM=$TOOLS/bin/micromamba
export MAMBA_ROOT_PREFIX=$TOOLS/mamba PIP_CACHE_DIR=$TOOLS/pipcache
mkdir -p $TOOLS/bin
echo "=== micromamba"
[ -x $MM ] || (cd $TOOLS && curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj bin/micromamba)
$MM --version
echo "=== create env $ENV (python 3.9)"
[ -x $ENV/bin/python ] || $MM create -y -q -p $ENV -c conda-forge python=3.9 pip
PY=$ENV/bin/python; $PY -V
$PY -m pip install -q --upgrade pip
# The yaml is a `pip freeze` of the authors' env (it contains pins that a resolver rejects together, e.g.
# omegaconf 2.1.1 with hydra-core 1.3.2), so it is installed verbatim with --no-deps. torch comes from the cu126
# index (the CUDA build already known to work on these nodes) instead of the default cu128 wheels + nvidia-* pins.
REQ=$ROOT/cluster/requirements-ecgfm.txt
sed -n '/- pip:/,$p' $ROOT/ecg-fm-benchmarking/ecg_fm_env.yaml | sed -n 's/^ *- \([^ ]*==[^ ]*\)$/\1/p' \
  | grep -v -E "^(fairseq-signals|torch|torchvision|triton|nvidia-[^=]*)==" > $REQ
echo "=== torch 2.8.0 (cu126)"; $PY -m pip install -q torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126
echo "=== $(wc -l < $REQ) pinned packages (--no-deps)"; $PY -m pip install -q --no-deps -r $REQ
# Modules the benchmark code imports on `import main_lite` that the ECG-FM yaml does not carry (all present in ~/myenv):
# the fastai v1 API (fastai.core, used by ecgfm_ked.py; the yaml pins fastai 2.7.19), biosppy and its dependencies, torchaudio.
echo "=== extras for the benchmark code"
$PY -m pip install -q --no-deps fastai==1.0.61 biosppy peakutils PyWavelets bidict shortuuid opencv-python-headless \
  beautifulsoup4 soupsieve bottleneck numexpr nvidia-ml-py3 mock
$PY -m pip install -q --no-deps torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu126
echo "=== fairseq-signals @ 571a124"
$PY -m pip install -q --no-deps "git+https://github.com/Jwoo5/fairseq-signals.git@571a124" || echo "FAIRSEQ_SIGNALS_INSTALL_FAILED"
# df_memmap.pkl files written under Python 3.13 reference pathlib._local (same shim as in ~/myenv)
cp /home/polina.kleidman/myenv/lib/python3.12/site-packages/zz_pathlib_local_shim.pth $($PY -c "import site; print(site.getsitepackages()[0])")/
echo "=== pip check (informative only)"; $PY -m pip check 2>&1 | head -30
echo "=== smoke test"
$PY - <<'PYEOF'
import torch, lightning, numpy, pandas, wfdb, h5py, resampy, sklearn
print("torch", torch.__version__, "lightning", lightning.__version__, "numpy", numpy.__version__, "pandas", pandas.__version__)
import fairseq_signals
print("fairseq_signals", getattr(fairseq_signals, "__version__", "?"), fairseq_signals.__file__)
from fairseq_signals.models.ecg_transformer import ECGTransformerFinetuningModel
print("ECGTransformerFinetuningModel import ok")
df = pandas.read_pickle("/home/polina.kleidman/ecg-fm-ood/data/proc/ptb-xl/records500/df_memmap.pkl"); print("ptb-xl df_memmap", df.shape)
PYEOF
echo "=== benchmark import in this env"
cd $ROOT/ecg-fm-benchmarking/code && $PY -c "import main_lite; print('main_lite import ok')" 2>&1 | tail -15
echo "DONE"
