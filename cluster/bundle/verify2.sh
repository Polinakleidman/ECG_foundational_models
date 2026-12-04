#!/bin/bash
# Stage 2 of the verification (DANA login node, CPU): unpack parts 3 and 4 next to parts 1 and 2, compare the data with
# the originals, check that every queue line has its data and source checkpoint, and repeat two evaluations on CPU.
set -u
OUT=/tmp/pk_bundle/out; T=/tmp/pk_bundle/test; H=/home/polina.kleidman; cd $T || exit 1
echo "=== $(date +%T) checksums"; (cd $OUT && sha256sum -c SHA256SUMS) || echo "FAIL checksums"
echo "=== $(date +%T) unpack 3, 4"
tar -xf $OUT/ecg_bundle_3_ckpt.tar || echo "FAIL unpack 3"
tar -xf $OUT/ecg_bundle_4_data.tar.gz || echo "FAIL unpack 4"
cd ecg-fm-ood; du -sh . data/proc outputs envs checkpoints 2>/dev/null
echo "=== $(date +%T) data vs originals (relative path and size; cmp for files below 2 GB)"
for d in data/proc/*/ data/proc/ptb-xl/records500/; do
  d=${d%/}; [ "$d" = data/proc/ptb-xl ] && continue
  if [ "$d" = data/proc/code15 ]; then ref=/tmp/pk_bundle/stage/ecg-fm-ood/$d; else ref=$H/ecg-fm-ood/$d; fi
  a=$(cd $d && find . -type f -printf '%P %s\n' | sort); b=$(cd $ref && find . -type f -printf '%P %s\n' | sort)
  nbad=0
  if [ "$a" = "$b" ]; then
    while read -r f s; do [ "$s" -lt 2000000000 ] && { cmp -s "$d/$f" "$ref/$f" || nbad=$((nbad+1)); }; done <<< "$a"
    echo "  $d: $(echo "$a" | wc -l) files, sizes equal, content mismatches: $nbad"
  else
    echo "  $d: FILE LIST DIFFERS"; diff <(echo "$a") <(echo "$b") | head -5
  fi
done
echo "=== $(date +%T) queue coverage"
envs/py312/bin/python3.12 - <<'PY'
import re, sys
from pathlib import Path
root = Path(".")
src = (root / "remote/claim.py").read_text()
ns = {}; exec(src[src.index("DATA = {"):src.index("def tag(")], ns); DATA = ns["DATA"]
lines = [l.strip() for l in (root / "cluster/queue.txt").read_text().splitlines() if l.strip()]
def ds_dir(ds):
    return DATA.get(ds.split("@")[0])
miss_data, miss_src, n_eval, n_train = set(), [], 0, 0
train_keys = set()
for l in lines:
    t = l.split()
    if t[0] != "eval":
        tag = "_r" + t[t.index("--label-ratio") + 1] if "--label-ratio" in t else ""
        train_keys.add(f"{t[2]}/{t[0]}_{t[1]}_s{t[3]}{tag}")
for l in lines:
    t = l.split()
    if t[0] == "eval":
        n_eval += 1; model, tr, ev, mode, seed = t[1:6]
        tag = "_r" + t[t.index("--label-ratio") + 1] if "--label-ratio" in t else ""
        key = f"{mode}/{model}_{tr}_s{seed}{tag}"; run = root / "outputs" / key
        ok = bool(list(run.glob("outputs/version_*/best_model.ckpt"))) and bool(list(run.glob("predictions/*/agg/*.npz")))
        if not ok and key not in train_keys: miss_src.append(l)
        need = [tr, ev]
    else:
        n_train += 1; need = [t[1]]
    for ds in need:
        d = ds_dir(ds)
        if d is None or not (root / "data/proc" / d / "memmap_meta.npz").exists() or not (root / "data/proc" / d / "df_memmap.pkl").exists():
            miss_data.add((ds, d))
print(f"queue: {len(lines)} lines ({n_eval} eval, {n_train} train); data folders missing: {sorted(miss_data)}; eval lines without source: {len(miss_src)}")
for l in miss_src[:10]: print("   ", l)
PY
echo "=== $(date +%T) CPU end-to-end: two evaluations from the relocated tree, clean environment"
sed -e 's/sys.exit(0 if torch.cuda.is_available() else 1)/sys.exit(0)/' -e 's/--export-predictions$/--export-predictions --gpus 0/' cluster/eval_bench.sh > $T/eval_cpu.sh
grep -c -- "--gpus 0" $T/eval_cpu.sh
one() {
  local run=outputs/xdomain/finetuning_linear/${1}_harm6_ptbxl__${2}_s0 log=$T/e2e_${1}.out
  rm -rf "$run"; local t0=$(date +%s)
  env -i PATH=/usr/bin:/bin HOME=$T/fakehome LANG=C.UTF-8 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 CUDA_VISIBLE_DEVICES= \
    bash $T/eval_cpu.sh $1 harm6_ptbxl $2 finetuning_linear 0 > "$log" 2>&1
  echo "--- $1 -> $2: $(( $(date +%s) - t0 )) s, $(grep -a '^EXIT' "$log" | tail -1)"
  if ls "$run"/predictions/*/agg/*.npz > /dev/null 2>&1; then
    envs/main/bin/python remote/check_run.py "$run" $3
  else
    echo "FAILED: no predictions"; tail -n 25 "$log" | cut -c1-300
  fi
  grep -a -n "/home/polina" "$log" | head -5
  rm -rf "$run"
}
one cpc harm6_georgia 0.9683
one ecg_fm harm6_code15 0.9704
echo "=== $(date +%T) VERIFY2_DONE"
