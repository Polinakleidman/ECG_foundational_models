#!/bin/bash
# Packs what has to go back to DANA: the test predictions and small log files of every run made here (no checkpoints),
# the queue bookkeeping and the job logs.   bash remote/pack_results.sh   ->  results_<host>_<date>.tar.gz in the bundle root
# With checkpoints of the trainings made here (large):   bash remote/pack_results.sh --with-ckpt
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); cd "$ROOT" || exit 1
out=results_$(hostname -s)_$(date +%Y%m%d_%H%M).tar.gz
EXC=(--exclude='*.ckpt'); [ "${1:-}" = --with-ckpt ] && EXC=(--exclude='last.ckpt')
# run folders are outputs/<mode>/<run> and outputs/xdomain/<mode>/<run>: -maxdepth 3 (first version) left the evaluations out
find outputs -mindepth 2 -maxdepth 4 -type d -name predictions | sed 's#/predictions$##' | sort > .runs_all.txt
grep -vxFf remote/shipped_runs.txt .runs_all.txt > .runs_new.txt
echo "$(wc -l < .runs_new.txt) run folders made here"
tar -czf "$out" "${EXC[@]}" -T .runs_new.txt cluster/queue.txt cluster/queue.finished cluster/queue.failed cluster/queue.running logs
rm -f .runs_all.txt .runs_new.txt
ls -la "$out"
