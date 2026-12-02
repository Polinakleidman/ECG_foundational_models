#!/bin/bash
# Import check of the ECG-FM environment (~/fmenv): installs modules that are still missing (--no-deps), at most 20 rounds.
#   bash cluster/check_fmenv.sh
PY=/home/polina.kleidman/fmenv/bin/python
export PIP_CACHE_DIR=/home/polina.kleidman/tools/pipcache PYTHONPATH=/home/polina.kleidman/ecg-fm-ood/src
cd /home/polina.kleidman/ecg-fm-ood/ecg-fm-benchmarking/code
declare -A PKG=( [sklearn]=scikit-learn [yaml]=pyyaml [cv2]=opencv-python-headless [PIL]=pillow [skimage]=scikit-image [pywt]=PyWavelets [bs4]=beautifulsoup4 [pynvml]=nvidia-ml-py3 [torchmetrics]=torchmetrics==1.8.2 )
# upstream fm_ecg.py imports ecgfm_ked.py, which needs the fastai v1 API (fastai.core); the yaml pins fastai 2.7.19
$PY -c "import fastai.core" 2>/dev/null || $PY -m pip install -q --no-deps fastai==1.0.61
for i in $(seq 1 20); do
  out=$($PY - 2>&1 <<'PYEOF'
import torch, lightning, numpy, pandas, wfdb, h5py, resampy, sklearn
print("torch", torch.__version__, "lightning", lightning.__version__, "numpy", numpy.__version__, "pandas", pandas.__version__)
import fairseq_signals
from fairseq_signals.models.ecg_transformer import ECGTransformerFinetuningConfig, ECGTransformerFinetuningModel
print("fairseq_signals", fairseq_signals.__file__)
df = pandas.read_pickle("/home/polina.kleidman/ecg-fm-ood/data/proc/ptb-xl/records500/df_memmap.pkl"); print("ptb-xl df_memmap", df.shape)
import main_lite
print("main_lite ok")
import ecg_fm_wrapper
print("ecg_fm_wrapper ok")
import input_tfm
print("ALL_OK")
PYEOF
)
  if echo "$out" | grep -q ALL_OK; then echo "$out" | grep -v Warning | tail -8; echo "round $i: ALL_OK"; break; fi
  mod=$(echo "$out" | sed -n "s/.*No module named '\([^'.]*\).*/\1/p" | tail -1)
  if [ -z "$mod" ] || [ "$mod" = "${last:-}" ]; then echo "round $i: unresolved error"; echo "$out" | tail -30; break; fi
  pkg=${PKG[$mod]:-$mod}
  echo "round $i: missing module $mod -> pip install --no-deps $pkg"
  $PY -m pip install -q --no-deps "$pkg" 2>&1 | tail -3; last=$mod
done
$PY -m pip check 2>&1 | head -20
echo "=== model smoke test"
cd /home/polina.kleidman/ecg-fm-ood && $PY src/smoke_ecgfm.py 2>&1 | grep -v -i "warning\|warn(" | tail -25
