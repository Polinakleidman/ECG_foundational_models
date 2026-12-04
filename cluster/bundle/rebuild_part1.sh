#!/bin/bash
# Rebuilds part 1 (code, runner scripts, README, pretrained checkpoints) after a change of README_REMOTE.md or remote/*.
set -euo pipefail
W=/tmp/pk_bundle; S=$W/stage/ecg-fm-ood; O=$W/out; H=/home/polina.kleidman
cp $W/in/README_REMOTE.md $S/; cp $W/in/remote/*.sh $W/in/remote/*.py $S/remote/; chmod +x $S/remote/*.sh
cd $W/stage
tar --exclude='*.zip' -cf - ecg-fm-ood/README_REMOTE.md ecg-fm-ood/remote ecg-fm-ood/cluster ecg-fm-ood/src ecg-fm-ood/ecg-fm-benchmarking ecg-fm-ood/data/labels -C $H ecg-fm-ood/checkpoints | pigz -1 -p 8 > $O/.part1.new
mv $O/.part1.new $O/ecg_bundle_1_code.tar.gz
cd $O && sha256sum ecg_bundle_* > SHA256SUMS && cat SHA256SUMS && ls -la --block-size=M $O | tail -5
echo "=== $(date +%T) PART1_DONE"
