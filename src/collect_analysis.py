"""Aggregate <run>/analysis.json files (written by src/analysis.py) into outputs/analysis.csv.

Columns: run identity (as in collect.py) + macro-AUROC with 95% bootstrap CI, AUPRC, pooled ECE, macro (per-label) ECE,
per-label ECE string, and macro-AUROC / macro-ECE per sex and age bin (if the test metadata could be aligned).
"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path("/home/polina.kleidman/ecg-fm-ood")
sys.path.insert(0, str(ROOT / "src"))
from analysis import RUN_RE  # noqa: E402

SUB = ["sex=female", "sex=male", "age_bin=<40", "age_bin=40-60", "age_bin=60-80", "age_bin=>80"]
rows = []
rel_rows = []
for js in sorted(ROOT.glob("outputs/**/analysis.json")):
    run_dir = js.parent
    if any(part.startswith(("stale_", "failed_")) for part in js.parts):  # superseded runs kept for the record (as in collect.py)
        continue
    rel = run_dir.relative_to(ROOT / "outputs")
    kind = "xdomain" if rel.parts[0] == "xdomain" else "train"
    mode = rel.parts[1] if kind == "xdomain" else rel.parts[0]
    if mode == "bad_ost":  # see collect.py
        kind, mode = ("xdomain" if "__" in rel.parts[-1] else "train"), "finetuning_linear"
    m = RUN_RE.match(run_dir.name)
    if not m:
        print("unparsed:", run_dir.name); continue
    r = json.loads(js.read_text())
    row = {"kind": kind, "mode": mode, "model": m.group(1), "train": m.group(2), "eval": m.group(3) or m.group(2),
           "seed": m.group(4), "ratio": m.group(5) or "100", "n_test": r["n_test"],
           "macro_auroc": round(r["macro_auroc"], 4), "ci_lo": round(r["macro_auroc_ci"][0], 4), "ci_hi": round(r["macro_auroc_ci"][1], 4),
           "n_boot": r.get("n_boot", ""),
           "macro_auprc": round(r["macro_auprc"], 4),
           "auprc_lo": round(r["macro_auprc_ci"][0], 4) if "macro_auprc_ci" in r else "", "auprc_hi": round(r["macro_auprc_ci"][1], 4) if "macro_auprc_ci" in r else "",
           "ece_pooled": round(r["ece"], 4), "macro_ece": round(r["macro_ece"], 4),
           "per_label_ece": " ".join(f"{k}:{v:.3f}" for k, v in r["per_label_ece"].items()) if len(r["per_label_ece"]) <= 8 else "",
           "subgroups": "ok" if "subgroups" in r else r.get("subgroup_warning", "no metadata")}
    for s in SUB:
        g = r.get("subgroups", {}).get(s)
        row[f"auroc[{s}]"] = round(g["macro_auroc"], 4) if g else ""
        row[f"n[{s}]"] = g["n"] if g else ""
        row[f"mece[{s}]"] = round(g["macro_ece"], 4) if g else ""
    rows.append(row)
    for b in r.get("reliability", []):  # pooled over (record, label) pairs, 15 equal-width confidence bins
        if b["n"]:
            rel_rows.append({k: row[k] for k in ("kind", "mode", "model", "train", "eval", "seed", "ratio")}
                            | {"bin": b["bin"], "conf": round(b["conf"], 5), "acc": round(b["acc"], 5), "n": b["n"]})
rows.sort(key=lambda r: (r["kind"], r["mode"], r["train"], r["eval"], r["model"], float(r["ratio"]), r["seed"]))
out = ROOT / "outputs" / "analysis.csv"
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print(f"{len(rows)} analyses -> {out}")
with open(ROOT / "outputs" / "reliability.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rel_rows[0].keys())); w.writeheader(); w.writerows(rel_rows)
print(f"{len(rel_rows)} reliability bins -> {ROOT / 'outputs' / 'reliability.csv'}")
