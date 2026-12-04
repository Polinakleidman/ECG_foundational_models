#!/bin/bash
# Rebuild part 1, refresh the code of the test tree from it (as if a newer part 1 were unpacked over an already bound tree),
# bind again, then run stage 3 with /home hidden.
set -u
bash /tmp/pk_bundle/in/rebuild_part1.sh || { echo "FAIL rebuild"; exit 1; }
T=/tmp/pk_bundle/test; cd $T/ecg-fm-ood || exit 1
rm -rf README_REMOTE.md remote cluster src ecg-fm-benchmarking data/labels checkpoints
cd $T && tar -xf /tmp/pk_bundle/out/ecg_bundle_1_code.tar.gz || { echo "FAIL unpack 1"; exit 1; }
cd $T/ecg-fm-ood && echo "before: $(grep -c polina.kleidman ecg-fm-benchmarking/code/clinical_ts/models/conf/data/ecg_ptbxl.yaml) DANA path(s) in the PTB-XL config"
bash remote/relocate.sh || { echo "FAIL relocate"; exit 1; }
grep -n "path:" ecg-fm-benchmarking/code/clinical_ts/models/conf/data/ecg_ptbxl.yaml
echo "text files of the code that still name the DANA home:"; grep -rIl "/home/polina.kleidman" cluster src ecg-fm-benchmarking checkpoints/cpc/*.yaml envs/main/pyvenv.cfg envs/main/bin envs/fm/bin 2>/dev/null | head
unshare -r -m bash /tmp/pk_bundle/in/verify3.sh
