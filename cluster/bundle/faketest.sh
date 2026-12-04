set -e
B=$1; T=$B/faketree; rm -rf $T
mkdir -p $T/cluster $T/remote $T/data/proc/georgia $T/data/proc/ptb-xl/records500 $T/logs
cp $B/remote/*.sh $B/remote/*.py $T/remote/
touch $T/data/proc/georgia/memmap_meta.npz $T/data/proc/ptb-xl/records500/memmap_meta.npz
cd $T
mkdir -p outputs/finetuning_linear/cpc_harm6_ptbxl_s0/predictions/x/agg; touch outputs/finetuning_linear/cpc_harm6_ptbxl_s0/predictions/x/agg/p.npz
cat > cluster/queue.txt <<'EOF'
eval s4 harm6_ptbxl harm6_georgia finetuning_linear 1 --label-ratio 5
s4 harm6_ptbxl finetuning_linear 1 --label-ratio 5
net1d ningbo finetuning_linear 0
eval cpc harm6_ptbxl harm6_georgia@center finetuning_linear 0
eval cpc harm6_ptbxl harm6_georgia finetuning_linear 0
EOF
cat > cluster/run_bench.sh <<'EOF'
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); echo "fake train $* on GPU $CUDA_VISIBLE_DEVICES"; sleep 2
TAG=""; [[ "$*" == *--label-ratio* ]] && TAG=_r5
d=$ROOT/outputs/$3/${1}_${2}_s${4}$TAG/predictions/x/agg; mkdir -p $d; touch $d/p.npz
EOF
cat > cluster/eval_bench.sh <<'EOF'
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); echo "fake eval $* on GPU $CUDA_VISIBLE_DEVICES"; sleep 1
[[ "$3" == *@center ]] && { echo "boom"; exit 1; }
TAG=""; [[ "$*" == *--label-ratio* ]] && TAG=_r5
d=$ROOT/outputs/xdomain/$4/${1}_${2}__${3}_s${5}$TAG/predictions/x/agg; mkdir -p $d; touch $d/p.npz
EOF
echo "$T" > .bundle_root; touch cluster/queue.done cluster/queue.running cluster/queue.finished cluster/queue.failed
sed -i.bak 's/sleep 60/sleep 1/' remote/worker.sh
bash remote/run_queue.sh 0 1 2>&1
echo "--- worker logs"; cat logs/worker_gpu*.log
echo "--- queue left"; cat cluster/queue.txt
echo "--- finished"; cat cluster/queue.finished
echo "--- failed"; cat cluster/queue.failed
echo "--- running"; cat cluster/queue.running
bash remote/status.sh | head -4
# interrupted-session recovery
printf '2026-12-04 10:00:00\tgpu0\tnet1d harm6_ptbxl finetuning_linear 0\n' > cluster/queue.running
mkdir -p outputs/finetuning_linear/net1d_harm6_ptbxl_s0/outputs
python3 remote/claim.py $T - --recover; echo "--- queue after recover"; cat cluster/queue.txt; ls outputs/finetuning_linear
