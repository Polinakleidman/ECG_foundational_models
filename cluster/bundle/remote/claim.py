"""Queue bookkeeping for remote/worker.sh (one worker per GPU). All operations hold one file lock.
  claim.py ROOT GPU                  -> prints "run|LINE" or "eval|LINE" (the line is moved from cluster/queue.txt to
                                        cluster/queue.running), "wait" (only evaluations whose source training is still
                                        running elsewhere), "blocked" (lines left, none can ever run) or "empty"
  claim.py ROOT GPU --release LINE   -> the job ended: LINE goes to cluster/queue.finished or cluster/queue.failed
  claim.py ROOT GPU --requeue LINE   -> the job could not start (no GPU): LINE goes back to the top of the queue
  claim.py ROOT - --recover          -> lines left in queue.running by an interrupted session go back to the queue
A line is eligible when its preprocessed data exist and, for "eval" lines, the source run has exported its test
predictions (the same rule as cluster/queue_runner.sh on DANA). Lines whose predictions already exist are dropped."""
import fcntl, glob, os, shutil, sys, time

root, gpu = sys.argv[1], sys.argv[2]
C = os.path.join(root, "cluster")
Q, DONE, RUNNING, FIN, FAIL = (os.path.join(C, n) for n in ("queue.txt", "queue.done", "queue.running", "queue.finished", "queue.failed"))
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


def parse(line):
    t = line.split()
    if t[0] == "eval":
        _, m, tr, ev, mode = t[:5]; seed = t[5] if len(t) > 5 else "0"
        return {"kind": "eval", "ds": ev, "run": f"{root}/outputs/xdomain/{mode}/{m}_{tr}__{ev}_s{seed}{tag(t)}",
                "src": f"{root}/outputs/{mode}/{m}_{tr}_s{seed}{tag(t)}"}
    m, ds, mode = t[:3]; seed = t[3] if len(t) > 3 else "0"
    return {"kind": "run", "ds": ds, "run": f"{root}/outputs/{mode}/{m}_{ds}_s{seed}{tag(t)}", "src": None}


def done(run):
    return bool(glob.glob(run + "/predictions/*/agg/*.npz"))


def data_ok(ds):
    return os.path.exists(os.path.join(root, "data/proc", DATA.get(ds.split("@")[0], "MISSING"), "memmap_meta.npz"))


def read(p):
    return open(p).read().splitlines() if os.path.exists(p) else []


def write(p, lines):
    with open(p + ".tmp", "w") as f:
        f.write("\n".join(lines) + ("\n" if lines else "")); f.flush(); os.fsync(f.fileno())
    os.replace(p + ".tmp", p)


def append(p, line):
    with open(p, "a") as f:
        f.write(line + "\n")


def real(lines):
    return [l for l in lines if l.strip() and not l.lstrip().startswith("#")]


now = time.strftime("%Y-%m-%d %H:%M:%S")
with open(os.path.join(C, ".queue.lock"), "w") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    queue, running = read(Q), read(RUNNING)
    if "--release" in sys.argv or "--requeue" in sys.argv:
        line = sys.argv[4]
        write(RUNNING, [l for l in running if l.split("\t")[-1] != line])
        if "--requeue" in sys.argv:
            write(Q, [line] + [l for l in queue if l.strip() != line.strip()])
            print("requeued")
        else:
            ok = done(parse(line)["run"])
            append(FIN if ok else FAIL, f"{now}\tgpu{gpu}\t{line}")
            print("ok" if ok else "failed")
    elif "--recover" in sys.argv:
        back = [l.split("\t")[-1] for l in running]
        for l in back:  # an interrupted run leaves a partial folder: start it again from a clean one
            r = parse(l)["run"]
            if not done(r):
                shutil.rmtree(r, ignore_errors=True)
        write(Q, back + [l for l in queue if l.strip() not in {b.strip() for b in back}]); write(RUNNING, [])
        print(f"recovered {len(back)}")
    else:
        active = {l.split("\t")[-1].strip() for l in running}
        keep, pick = [], None
        for l in queue:
            if pick is not None or not l.strip() or l.lstrip().startswith("#"):
                keep.append(l); continue
            if l.strip() in active:      # duplicate of a line that is running right now
                continue
            p = parse(l)
            if done(p["run"]):           # finished earlier
                append(DONE, l); continue
            if data_ok(p["ds"]) and (p["kind"] == "run" or done(p["src"])):
                pick = (p["kind"], l)
            else:
                keep.append(l)
        write(Q, keep)
        if pick:
            append(DONE, pick[1]); append(RUNNING, f"{now}\tgpu{gpu}\t{pick[1]}")
            print(f"{pick[0]}|{pick[1]}")
        elif not real(keep):
            print("empty")
        else:
            print("wait" if running else "blocked")
