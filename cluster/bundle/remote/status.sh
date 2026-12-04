#!/bin/bash
# Progress of the queue:  bash remote/status.sh
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); C=$ROOT/cluster
n() { cat "$1" 2>/dev/null | grep -c . ; true; }
echo "left in queue: $(n $C/queue.txt)   running: $(n $C/queue.running)   finished: $(n $C/queue.finished)   failed: $(n $C/queue.failed)"
[ -s $C/queue.running ] && { echo "--- running"; cat $C/queue.running; }
[ -s $C/queue.failed ] && { echo "--- failed"; cat $C/queue.failed; }
echo "--- last worker messages"; tail -q -n 2 $ROOT/logs/worker_gpu*.log 2>/dev/null
command -v nvidia-smi > /dev/null && nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv,noheader
