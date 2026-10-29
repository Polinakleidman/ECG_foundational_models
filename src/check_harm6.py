"""Sanity-check the harmonized 6-label mapping on preprocessed datasets: prints positives per label and split.

python src/check_harm6.py ptbxl=data/proc/ptb-xl/records500 chapman=data/proc/chapman ...
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harm6  # noqa: E402

for arg in sys.argv[1:]:
    name, path = arg.split("=", 1)
    df = pd.read_pickle(Path(path) / "df_memmap.pkl")
    print(f"\n== {name}: {len(df)} rows; columns: {[c for c in df.columns if 'label' in c][:8]}")
    d = harm6.prepare(df, name)
    tot = harm6.summary(d)
    print("  all:", tot)
    mx = d.strat_fold.max()
    for nm, part in [("train", d[d.strat_fold < mx - 1]), ("val", d[d.strat_fold == mx - 1]), ("test", d[d.strat_fold == mx])]:
        print(f"  {nm}:", harm6.summary(part))
