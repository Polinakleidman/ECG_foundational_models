"""Collect test macro-AUROC (agg) from all finished runs into a markdown table + CSV.

python src/collect.py            -> prints table, writes outputs/results.csv
"""
import csv
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path("/home/polina.kleidman/ecg-fm-ood")
sys.path.insert(0, str(ROOT / "src"))
from analysis import load_run, macro_auroc, macro_auprc  # noqa: E402

rows = []
for npz in sorted(ROOT.glob("outputs/**/predictions/*/agg/test_0_epoch_*_agg.npz")):
    if any(part.startswith(("failed_", "stale_")) for part in npz.parts):  # superseded run dirs kept for the record
        continue
    run_dir = npz.parents[3]
    rel = run_dir.relative_to(ROOT / "outputs")
    kind = "xdomain" if rel.parts[0] == "xdomain" else "train"
    mode = rel.parts[1] if kind == "xdomain" else rel.parts[0]
    if mode == "bad_ost":  # runs whose checkpoint became unreadable (Lustre OST failure); predictions are still valid
        kind, mode = ("xdomain" if "__" in rel.parts[-1] else "train"), "finetuning_linear"
    name = rel.parts[-1]
    m = re.match(r"(.+?)_((?:harm6_\w+?|chagas_\w+?|acs_\w+?|ptbxl_\w+?|code15_diag|code_test|chapman|sph|ningbo|georgia|cpsc2018|cpsc_extra|ptb)(?:@[\w+.]+?)?)(?:__(\S+?))?_s(\d+)(?:_r([\d.]+))?$", name)
    if not m:
        print("unparsed:", name); continue
    model, train_ds, eval_ds, seed = m.group(1), m.group(2), m.group(3) or m.group(2), m.group(4)
    ratio = m.group(5) or "100"
    try:
        p, y, labels = load_run(run_dir)
        auc, per = macro_auroc(y, p, labels)
        rows.append({"kind": kind, "mode": mode, "model": model, "train": train_ds, "eval": eval_ds, "seed": seed, "ratio": ratio,
                     "n_test": len(y), "macro_auroc": round(auc, 4), "macro_auprc": round(macro_auprc(y, p), 4),
                     "per_label": " ".join(f"{k}:{v:.3f}" for k, v in per.items()) if len(per) <= 8 else ""})
    except Exception as e:
        rows.append({"kind": kind, "mode": mode, "model": model, "train": train_ds, "eval": eval_ds, "seed": seed, "ratio": ratio,
                     "n_test": -1, "macro_auroc": float("nan"), "macro_auprc": float("nan"), "per_label": f"ERR {e}"})

rows.sort(key=lambda r: (r["kind"], r["mode"], r["train"], r["eval"], r["model"], float(r["ratio"]), r["seed"]))
out = ROOT / "outputs" / "results.csv"
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print(f"| kind | mode | model | train | eval | seed | ratio | n | AUROC | AUPRC | per-label |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for r in rows:
    print(f"| {r['kind']} | {r['mode']} | {r['model']} | {r['train']} | {r['eval']} | {r['seed']} | {r['ratio']} | {r['n_test']} | {r['macro_auroc']} | {r['macro_auprc']} | {r['per_label']} |")
print(f"\n{len(rows)} runs -> {out}")
