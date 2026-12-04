#!/bin/bash
# Runs cluster/queue.txt on the given GPUs, one job per GPU, until the queue is empty.
#   bash remote/run_queue.sh 0 1 2 3            (GPU indices as nvidia-smi shows them; default: 0 1 2 3)
# It blocks until all workers have finished, so start it inside tmux/screen, as a batch job, or with
#   nohup bash remote/run_queue.sh 0 1 2 3 > logs/run_queue.log 2>&1 &
# Stop after the current jobs: touch remote/STOP   (remove the file before the next start).
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
GPUS=${*:-0 1 2 3}
[ "$(cat "$ROOT/.bundle_root" 2>/dev/null)" = "$ROOT" ] || bash "$ROOT/remote/relocate.sh" || exit 1
PY=$ROOT/envs/py312/bin/python3.12; [ -x "$PY" ] || PY=python3
mkdir -p "$ROOT/logs"
if [ -s "$ROOT/remote/workers.pid" ] && kill -0 $(cat "$ROOT/remote/workers.pid") 2>/dev/null; then
  echo "workers are already running (pids in remote/workers.pid); stop them first"; exit 1
fi
[ -s "$ROOT/cluster/queue.running" ] && echo "previous session was interrupted: $($PY "$ROOT/remote/claim.py" "$ROOT" - --recover) line(s) go back to the queue"
: > "$ROOT/remote/workers.pid"
for g in $GPUS; do
  bash "$ROOT/remote/worker.sh" "$g" >> "$ROOT/logs/worker_gpu$g.log" 2>&1 &
  echo $! >> "$ROOT/remote/workers.pid"; echo "GPU $g: worker started (pid $!), log logs/worker_gpu$g.log"
  sleep 15   # staggered start: the first jobs do not initialise their experiment logs in the same second
done
wait
rm -f "$ROOT/remote/workers.pid"
echo "all workers finished: $(grep -c . "$ROOT/cluster/queue.finished") finished, $(grep -c . "$ROOT/cluster/queue.failed") failed, $(grep -vc '^#' "$ROOT/cluster/queue.txt") left in the queue"
