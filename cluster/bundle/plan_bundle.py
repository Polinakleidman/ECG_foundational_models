"""Plan the remote bundle: which queue lines, data folders and source checkpoints are needed.
Run on DANA:  python3 plan_bundle.py [--write DIR]   (stdlib only)"""
import glob, json, os, sys
ROOT = "/home/polina.kleidman/ecg-fm-ood"
DATA = {"ptb": "ptb", "ningbo": "ningbo", "cpsc2018": "cpsc2018", "cpsc_extra": "cpsc_extra", "georgia": "georgia",
        "chapman": "chapman", "sph": "sph", "code15_diag": "code15", "code_test": "code_test",
        "ptbxl_super": "ptb-xl/records500", "ptbxl_sub": "ptb-xl/records500", "ptbxl_all": "ptb-xl/records500",
        "harm6_ptbxl": "ptb-xl/records500", "chagas_ptbxl": "ptb-xl/records500", "harm6_code15": "code15",
        "chagas_code15": "code15", "chagas_code15_7s": "code15", "chagas_strong": "chagas_strong", "harm6_code15all": "code15",
        "harm6_code_test": "code_test", "harm6_code_testall": "code_test", "chagas_samitrop": "samitrop", "acs_chongqing": "chongqing"}
for d in ["chapman", "sph", "cpsc2018", "cpsc_extra", "georgia", "ningbo"]:
    DATA["harm6_" + d] = d


def tag(t):
    return f"_r{t[t.index('--label-ratio') + 1]}" if "--label-ratio" in t else ""


def parse(l):
    t = l.split()
    if t[0] == "eval":
        _, m, tr, ev, mode = t[:5]; seed = t[5] if len(t) > 5 and t[5].isdigit() else "0"
        return dict(kind="eval", model=m, train=tr, ev=ev, mode=mode, seed=seed, tag=tag(t),
                    run=f"outputs/xdomain/{mode}/{m}_{tr}__{ev}_s{seed}{tag(t)}", src=f"outputs/{mode}/{m}_{tr}_s{seed}{tag(t)}")
    m, ds, mode = t[:3]; seed = t[3] if len(t) > 3 and t[3].isdigit() else "0"
    return dict(kind="train", model=m, train=ds, mode=mode, seed=seed, tag=tag(t), run=f"outputs/{mode}/{m}_{ds}_s{seed}{tag(t)}")


def done(run):
    return bool(glob.glob(f"{ROOT}/{run}/predictions/*/agg/*.npz"))


queue = [l.strip() for l in open(f"{ROOT}/cluster/queue.txt") if l.strip() and not l.startswith("#")]
# lines already handed to Slurm on DANA but not finished (running, pending or failed): the remote copy must not depend on them
recent = [l.strip() for l in open(f"{ROOT}/cluster/queue.done").read().splitlines()[-60:] if l.strip() and not l.startswith("#")]
inflight = []
for l in recent:
    if l not in inflight and l not in queue and not done(parse(l)["run"]):
        inflight.append(l)
lines, seen = [], set()
for l in inflight + queue:
    p = parse(l)
    if p["run"] in seen or done(p["run"]):
        continue
    seen.add(p["run"]); lines.append(l)
trained_here = {parse(l)["run"] for l in lines if parse(l)["kind"] == "train"}
data, src_runs, missing = set(), {}, []
for l in lines:
    p = parse(l)
    for ds in ([p["train"], p["ev"]] if p["kind"] == "eval" else [p["train"]]):
        data.add(DATA[ds.split("@")[0]])
    if p["kind"] == "eval" and p["src"] not in trained_here:
        ck = sorted(glob.glob(f"{ROOT}/{p['src']}/outputs/version_*/best_model.ckpt"), key=os.path.getmtime)
        if ck and done(p["src"]):
            src_runs[p["src"]] = ck[-1]
        else:
            missing.append((l, p["src"]))
n_ev = sum(parse(l)["kind"] == "eval" for l in lines)
print(f"lines {len(lines)} (eval {n_ev}, train {len(lines) - n_ev}); in-flight on DANA added: {len(inflight)}")
for l in inflight: print("  inflight:", l)
print("data folders:", sorted(data))
tot = sum(os.path.getsize(c) for c in src_runs.values())
print(f"source runs {len(src_runs)}, best_model.ckpt total {tot / 2**30:.1f} GiB")
by = {}
for s, c in src_runs.items():
    k = os.path.basename(s).split("_harm6")[0].split("_chagas")[0].split("_ptbxl")[0].split("_acs")[0]
    by.setdefault(k, [0, 0]); by[k][0] += 1; by[k][1] += os.path.getsize(c)
for k, (n, b) in sorted(by.items()): print(f"  {k:22s} {n:3d} runs {b / 2**30:6.2f} GiB")
print("eval lines whose source is neither finished nor trained in this queue:", len(missing))
for l, s in missing: print("  MISSING:", l)
if "--write" in sys.argv:
    out = sys.argv[sys.argv.index("--write") + 1]; os.makedirs(out, exist_ok=True)
    open(f"{out}/queue.txt", "w").write("\n".join(lines) + "\n")
    json.dump({"data": sorted(data), "src_runs": src_runs, "missing": missing, "inflight": inflight}, open(f"{out}/plan.json", "w"), indent=1)
    print("written", out)
