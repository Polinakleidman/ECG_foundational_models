"""Insert the ECG-FM queue (cluster/queue_week9c.txt) into cluster/queue.txt: block A at the front, the later
trainings spread out (one after every 45 remaining lines) so that one GPU slot stays free for the pending evals."""
import os
root = "/home/polina.kleidman/ecg-fm-ood/cluster/"
new = open(root + "queue_week9c.txt").read().splitlines()
b = next(i for i, l in enumerate(new) if l.startswith("# block B"))
c = next(i for i, l in enumerate(new) if l.startswith("# block C"))
A, B, C = new[:b], new[b:c], new[c:]
s2 = next(i for i, l in enumerate(C) if l.startswith("ecg_fm harm6_ptbxl finetuning_linear 2"))
chunks = [[B[0], B[1]], [B[2]], C[:s2], C[s2:]]  # ptbxl_all | chongqing | seed 1 (+evals) | seed 2 (+evals)
q = open(root + "queue.txt").read().splitlines()
assert not any(l.startswith("ecg_fm ") or l.startswith("eval ecg_fm ") for l in q), "already inserted"
out = list(A)
for k, ch in enumerate(chunks):
    out += q[k * 45:(k + 1) * 45] + ch
out += q[len(chunks) * 45:]
tmp = root + "queue.txt.tmp"
open(tmp, "w").write("\n".join(out) + "\n"); os.replace(tmp, root + "queue.txt")
print("queue lines:", len(q), "->", len(out))
