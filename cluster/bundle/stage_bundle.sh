#!/bin/bash
# Builds the remote bundle on the DANA login node (node-local /tmp: the home quota is not touched).
#   setsid nohup nice -n 19 ionice -c 3 bash /tmp/pk_bundle/in/stage_bundle.sh > /tmp/pk_bundle/stage.log 2>&1 < /dev/null &
set -uo pipefail
H=/home/polina.kleidman; R=$H/ecg-fm-ood; W=/tmp/pk_bundle; S=$W/stage/ecg-fm-ood; O=$W/out
mkdir -p $S/data $S/envs $O $W/plan
step() { echo "=== $(date +%T) $*"; }
echo "host $(hostname)"
step code
rsync -a --delete --exclude .git --exclude mlruns --exclude __pycache__ --exclude lightning_logs $R/ecg-fm-benchmarking $S/ || exit 1
rsync -a --delete --exclude __pycache__ $R/src $S/ || exit 1
rsync -a --delete --exclude 'queue.txt*' --exclude 'queue.done' --exclude bad_nodes.txt --exclude .new --exclude .wtest --exclude .gitignore $R/cluster $S/ || exit 1
rsync -a --delete $R/data/labels $S/data/ || exit 1
cp $W/in/README_REMOTE.md $S/; rm -rf $S/remote; mkdir -p $S/remote; cp $W/in/remote/* $S/remote/; chmod +x $S/remote/*.sh
step queue
python3 $W/in/plan_bundle.py --write $W/plan || exit 1
cp $W/plan/queue.txt $S/cluster/queue.txt
for f in queue.done queue.running queue.finished queue.failed bad_nodes.txt; do : > $S/cluster/$f; done
python3 - $W/plan <<'PY'
import json, os, sys
d = sys.argv[1]; p = json.load(open(d + "/plan.json")); H = "/home/polina.kleidman/"
with open(d + "/ckpt_files.txt", "w") as f, open(d + "/shipped_runs.txt", "w") as g:
    for src, ck in sorted(p["src_runs"].items()):
        assert ck.startswith(H)
        f.write(ck[len(H):] + "\n"); f.write(f"ecg-fm-ood/{src}/predictions\n"); g.write(src + "\n")
print("source runs", len(p["src_runs"]))
PY
cp $W/plan/shipped_runs.txt $S/remote/shipped_runs.txt
step freeze
$H/myenv/bin/python -m pip freeze > $S/remote/env_main_freeze.txt 2>/dev/null; $H/fmenv/bin/python -m pip freeze > $S/remote/env_fm_freeze.txt 2>/dev/null
wc -l $S/remote/env_*_freeze.txt
step envs
rsync -a --delete --exclude __pycache__ $H/myenv/ $S/envs/main/ || exit 1
rsync -a --delete --exclude __pycache__ $H/fmenv/ $S/envs/fm/ || exit 1
du -sh $S/envs/*
step "code15 subset"
$H/myenv/bin/python $W/in/make_code15_subset.py $R/data/proc/code15 $S/data/proc/code15 || exit 1
ls -la $S/data/proc/code15
step "archive 1 code"
cd $W/stage
tar --exclude='*.zip' -cf - ecg-fm-ood/README_REMOTE.md ecg-fm-ood/remote ecg-fm-ood/cluster ecg-fm-ood/src ecg-fm-ood/ecg-fm-benchmarking ecg-fm-ood/data/labels -C $H ecg-fm-ood/checkpoints | pigz -1 -p 8 > $O/ecg_bundle_1_code.tar.gz || exit 1
step "archive 2 envs"
tar -C $W/stage -cf - ecg-fm-ood/envs | pigz -1 -p 8 > $O/ecg_bundle_2_envs.tar.gz || exit 1
step "archive 3 ckpt"
tar -C $H -cf $O/ecg_bundle_3_ckpt.tar -T $W/plan/ckpt_files.txt || exit 1
step "archive 4 data"
D=""; for d in chagas_strong chapman chongqing code_test cpsc2018 cpsc_extra georgia ningbo ptb-xl sph; do D="$D ecg-fm-ood/data/proc/$d"; done
tar -C $H -cf - $D -C $W/stage ecg-fm-ood/data/proc/code15 | pigz -1 -p 8 > $O/ecg_bundle_4_data.tar.gz || exit 1
step sha256
cd $O && sha256sum ecg_bundle_* > SHA256SUMS && cat SHA256SUMS && ls -la --block-size=M $O
step BUNDLE_DONE
