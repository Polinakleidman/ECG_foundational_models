#!/bin/bash
# Puts the lines of cluster/queue.failed back at the top of the queue (after the cause has been fixed).
#   bash remote/retry_failed.sh      then start remote/run_queue.sh again if it is not running
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); C=$ROOT/cluster
[ -s $C/queue.failed ] || { echo "no failed lines"; exit 0; }
cut -f3- $C/queue.failed | awk '!seen[$0]++' > $C/.retry.tmp
grep -vxFf $C/.retry.tmp $C/queue.txt >> $C/.retry.tmp
mv $C/.retry.tmp $C/queue.txt; mv $C/queue.failed $C/queue.failed.$(date +%m%d_%H%M)
: > $C/queue.failed
echo "queue now has $(grep -c . $C/queue.txt) lines"
