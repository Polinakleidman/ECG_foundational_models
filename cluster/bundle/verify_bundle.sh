#!/bin/bash
# Verification on the DANA login node (CPU only): unpack parts 1 and 2 into another directory, relocate, and check that
# both environments import the benchmark code without touching the original home directories.
set -u
OUT=/tmp/pk_bundle/out; T=/tmp/pk_bundle/test
rm -rf $T; mkdir -p $T/fakehome; cd $T
echo "=== $(date +%T) unpack 1, 2"
tar -xf $OUT/ecg_bundle_1_code.tar.gz || { echo "FAIL unpack 1"; exit 1; }
tar -xf $OUT/ecg_bundle_2_envs.tar.gz || { echo "FAIL unpack 2"; exit 1; }
ls; cd ecg-fm-ood || exit 1; ls
echo "=== $(date +%T) relocate"
bash remote/relocate.sh; echo "relocate rc=$?"; cat .bundle_root
echo "--- text files that still name the DANA home (expected: comments or none)"
grep -rIn "/home/polina.kleidman" cluster src remote README_REMOTE.md ecg-fm-benchmarking/code/*.py checkpoints/cpc/*.yaml envs/main/pyvenv.cfg 2>/dev/null | cut -c1-200 | head -20
echo "--- scripts in env bin dirs that still name the DANA home"
grep -rIl "/home/polina.kleidman" envs/main/bin envs/fm/bin 2>/dev/null | head
echo "--- venv interpreter"; ls -la envs/main/bin/python*; cat envs/main/pyvenv.cfg
CLEAN="env -i PATH=/usr/bin:/bin HOME=$T/fakehome LANG=C.UTF-8"
CHECK='
import sys, os
bad = sorted({getattr(m, "__file__", None) or "" for m in list(sys.modules.values()) if (getattr(m, "__file__", None) or "").startswith("/home/")})
print("modules loaded from /home:", len(bad), bad[:5])
print("sys.path entries under /home:", [p for p in sys.path if p.startswith("/home/")])
'
echo "=== $(date +%T) main env"
$CLEAN bash -c "
source envs/main/bin/activate
echo python: \$(which python) \$(python -V 2>&1)
python -c 'import sys; print(\"prefix\", sys.prefix); print(\"base\", sys.base_prefix)'
cd ecg-fm-benchmarking/code
python - <<PY
import torch, lightning, numpy, pandas, sklearn, scipy
print('torch', torch.__version__, 'cuda build', torch.version.cuda, 'lightning', lightning.__version__, 'numpy', numpy.__version__)
import main_lite
print('main_lite imported from', main_lite.__file__)
import tasks, input_tfm
print('tasks from', tasks.__file__, 'LABELS', getattr(tasks, 'LABELS', None))
$CHECK
PY
"
echo "main env rc=$?"
echo "=== $(date +%T) fm env"
$CLEAN bash -c "
export PATH=$T/ecg-fm-ood/envs/fm/bin:\$PATH
echo python: \$(which python) \$(python -V 2>&1)
cd ecg-fm-benchmarking/code
python - <<PY
import torch, lightning, numpy
print('torch', torch.__version__, 'cuda build', torch.version.cuda, 'lightning', lightning.__version__, 'numpy', numpy.__version__)
import fairseq_signals
print('fairseq_signals from', fairseq_signals.__file__)
import main_lite
print('main_lite imported from', main_lite.__file__)
$CHECK
PY
"
echo "fm env rc=$?"
echo "=== $(date +%T) runner bookkeeping (no jobs started)"
wc -l cluster/queue.txt; head -3 cluster/queue.txt
python3 remote/claim.py "$PWD" 0 --recover; echo "recover rc=$?"
bash remote/status.sh 2>&1 | head -20
echo "=== $(date +%T) VERIFY_DONE"
