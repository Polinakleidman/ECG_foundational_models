"""Merge results computed on a second cluster (bundle of 2026-12-04, cluster/bundle/) into this tree.
Run on DANA from the project root with the main environment:

  python cluster/merge_remote.py STAGE [--apply]

STAGE is the folder into which results_<host>_<date>.tar.gz was unpacked (it contains outputs/).
A training run and the evaluations of its checkpoint are always taken from one place:
  - evaluation of a checkpoint trained here before the snapshot (shipped with the bundle): the checkpoint is the same on
    both sides, so the local result is kept if there is one and the difference is reported as a cross-cluster check;
    otherwise the remote result is copied;
  - training made after the snapshot, with its evaluations ("family"): the local family is kept if it is complete here,
    otherwise the whole family is copied from the remote side and local leftovers go to incoming/replaced_local/.
Copied run folders get an ORIGIN.txt (they carry predictions and logs, no checkpoint).
With --repeats=K a family that exists on both sides is not thrown away: the remote one is copied as a further repetition
with repetition index + K (run names ..._s<seed+K>). The released code does not fix seeds, so it is an independent run.
Without --apply only the plan is printed."""
import re
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from analysis import load_run, macro_auroc  # noqa: E402

stage = Path(sys.argv[1]).resolve()
apply = "--apply" in sys.argv[2:]
origin = next((a.split("=", 1)[1] for a in sys.argv[2:] if a.startswith("--origin=")), "second cluster")
repeats = int(next((a.split("=", 1)[1] for a in sys.argv[2:] if a.startswith("--repeats=")), 0))


def has_pred(d: Path):
    return d.is_dir() and any(d.glob("predictions/*/agg/test_0_epoch_*_agg.npz"))


def auc(d: Path):
    try:
        p, y, labels = load_run(d)
        return macro_auroc(y, p, labels)[0], len(y)
    except Exception as e:  # noqa: BLE001
        print(f"   cannot read {d}: {e}")
        return float("nan"), 0


def source_of(rel: str):
    """outputs/xdomain/<mode>/<model>_<train>__<eval>_s<seed>[_rN] -> outputs/<mode>/<model>_<train>_s<seed>[_rN]"""
    parts = rel.split("/")
    if parts[1] != "xdomain":
        return None
    left, right = parts[3].split("__", 1)
    m = re.match(r"^.+_s(\d+)(_r[\d.]+)?$", right)
    return f"outputs/{parts[2]}/{left}_s{m.group(1)}{m.group(2) or ''}"


remote = sorted(str(d.parent.relative_to(stage)) for d in stage.glob("outputs/**/predictions") if has_pred(d.parent))
remote_set = set(remote)
trainings = [r for r in remote if source_of(r) is None]
families = {t: [t] for t in trainings}
shipped_evals = []
for r in remote:
    s = source_of(r)
    if s is None:
        continue
    (families[s].append(r) if s in families else shipped_evals.append(r))
print(f"remote: {len(remote)} finished runs = {len(trainings)} trainings, "
      f"{sum(len(v) - 1 for v in families.values())} evaluations of them, {len(shipped_evals)} evaluations of shipped checkpoints")

copy, replace, rows, as_rep = [], [], [], []
# 1. evaluations of shipped checkpoints
both = 0
for r in shipped_evals:
    if has_pred(ROOT / r):
        both += 1
        a, n = auc(ROOT / r); b, m = auc(stage / r)
        rows.append((0.0 if a != a and b != b else abs(a - b), r, a, b, n, m))  # undefined on both sides (no positives) counts as equal
    else:
        copy.append(r)
        if (ROOT / r).exists():
            replace.append(r)
rows.sort(reverse=True)
print(f"\n== evaluations of shipped checkpoints: {both} computed on both sides, {len(shipped_evals) - both} only remote")
if rows:
    bad = [x for x in rows if not x[0] <= 0.002 or x[4] != x[5]]
    print(f"   identical to 4 decimals: {sum(x[0] < 5e-5 for x in rows)} of {len(rows)}")
    print(f"   largest |local - remote| macro-AUROC: {rows[0][0]:.4f} ({rows[0][1]}); differences above 0.002 or other n: {len(bad)}")
    for d, r, a, b, n, m in bad[:20]:
        print(f"   DIFFERENT  local {a:.4f} (n {n})  remote {b:.4f} (n {m})  {r}")

# 2. families trained after the snapshot
print("\n== trainings made after the snapshot (with their evaluations)")
keep_local, take_remote = 0, 0
for t, members in sorted(families.items()):
    local_done = [m for m in members if has_pred(ROOT / m)]
    if len(local_done) == len(members):
        keep_local += 1
        a, _ = auc(ROOT / t); b, _ = auc(stage / t)
        print(f"   keep local   {t}  ({len(members) - 1} evals)  test macro-AUROC local {a:.4f}, remote {b:.4f}")
        if repeats and not (ROOT / t / "ORIGIN.txt").exists():  # the local family was made here: keep the remote one as a repetition
            for m in members:
                as_rep.append((m, re.sub(r"_s(\d+)(_r[\d.]+)?$", lambda x: f"_s{int(x.group(1)) + repeats}{x.group(2) or ''}", m)))
    else:
        take_remote += 1
        b, n = auc(stage / t)
        print(f"   take remote  {t}  ({len(members) - 1} evals; local has {len(local_done)} of {len(members)})  remote {b:.4f} (n {n})")
        for m in members:
            copy.append(m)
            if (ROOT / m).exists():
                replace.append(m)
print(f"   families kept local: {keep_local}, taken from remote: {take_remote}")
print(f"\nplan: copy {len(copy)} run folders, of which {len(replace)} replace a local folder (moved to incoming/replaced_local/)")
if repeats:
    todo = [(m, n) for m, n in as_rep if not has_pred(ROOT / n)]
    print(f"repetitions: {len(as_rep)} remote run folders of {len({source_of(m) or m for m, _ in as_rep})} families to keep as index + {repeats}; {len(todo)} not here yet")
if not apply:
    print("dry run; add --apply to carry it out")
    sys.exit(0)

stamp = time.strftime("%Y-%m-%d %H:%M")
for r in copy:
    dst = ROOT / r
    if dst.exists():
        aside = ROOT / "incoming/replaced_local" / Path(r).relative_to("outputs")  # outside outputs/: not collected
        aside.parent.mkdir(parents=True, exist_ok=True)
        if aside.exists():
            shutil.rmtree(aside)
        shutil.move(str(dst), str(aside))
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(stage / r, dst)
    (dst / "ORIGIN.txt").write_text(f"computed on {origin} from the bundle of 2026-12-04, merged {stamp}; predictions and logs only, no checkpoint\n")
print(f"copied {len(copy)} run folders")
for m, n in (as_rep if repeats else []):
    if has_pred(ROOT / n):
        continue
    (ROOT / n).parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(stage / m, ROOT / n)
    (ROOT / n / "ORIGIN.txt").write_text(f"independent repetition of {m} computed on {origin} from the bundle of 2026-12-04, merged {stamp}; predictions and logs only, no checkpoint\n")
if repeats:
    print(f"repetitions copied: {len(as_rep)}")
