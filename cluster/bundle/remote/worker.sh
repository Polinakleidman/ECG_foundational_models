#!/bin/bash
# One worker = one GPU: takes the next runnable line of cluster/queue.txt, runs it, repeats. Started by remote/run_queue.sh.
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
G=$1
PY=$ROOT/envs/py312/bin/python3.12; [ -x "$PY" ] || PY=python3
export CUDA_VISIBLE_DEVICES=$G
ts() { date '+%F %T'; }
while true; do
  if [ -e "$ROOT/remote/STOP" ]; then echo "$(ts) gpu $G: remote/STOP exists, worker exits"; break; fi
  sel=$($PY "$ROOT/remote/claim.py" "$ROOT" "$G")
  status=${sel%%|*}; line=${sel#*|}
  case $status in
    wait)    sleep 60;;
    empty)   echo "$(ts) gpu $G: queue is empty, worker exits"; break;;
    blocked) echo "$(ts) gpu $G: the remaining lines cannot run (data folder missing or source run failed; see bash remote/status.sh), worker exits"; break;;
    run|eval)
      log=$ROOT/logs/${status}_gpu${G}_$(date +%m%d_%H%M%S).out
      echo "$(ts) gpu $G: start [$line] log $log"
      set -- $line
      if [ "$status" = eval ]; then shift; bash "$ROOT/cluster/eval_bench.sh" "$@" > "$log" 2>&1
      else bash "$ROOT/cluster/run_bench.sh" "$@" > "$log" 2>&1; fi
      if grep -q "^NO_CUDA" "$log"; then
        $PY "$ROOT/remote/claim.py" "$ROOT" "$G" --requeue "$line" > /dev/null
        echo "$(ts) gpu $G: PyTorch does not see this GPU (see $log); line returned to the queue, worker exits"; break
      fi
      res=$($PY "$ROOT/remote/claim.py" "$ROOT" "$G" --release "$line")
      echo "$(ts) gpu $G: $res [$line]"
      ;;
    *) echo "$(ts) gpu $G: unexpected answer from claim.py: $sel"; sleep 60;;
  esac
done
