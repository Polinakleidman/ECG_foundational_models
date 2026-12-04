"""Macro-AUROC of one finished run, computed as in src/collect.py; optional comparison with a reference value.
  python remote/check_run.py RUN_DIR [EXPECTED]   -> exit code 1 if |AUROC - EXPECTED| > 0.002"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from analysis import load_run, macro_auroc  # noqa: E402

p, y, labels = load_run(Path(sys.argv[1]))
auc, per = macro_auroc(y, p, labels)
msg = f"n_test {len(y)}  macro-AUROC {auc:.4f}"
if len(sys.argv) > 2:
    exp = float(sys.argv[2]); ok = abs(auc - exp) <= 0.002
    print(f"{msg}  reference from DANA {exp:.4f}  ->  {'OK' if ok else 'DIFFERENT'}"); sys.exit(0 if ok else 1)
print(msg)
