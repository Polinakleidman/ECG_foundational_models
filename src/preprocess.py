"""Preprocess raw ECG datasets into the benchmark's memmap format.

Script version of the upstream `preprocess_ecg_dataset.ipynb` (AI4HealthUOL/ecg-fm-benchmarking),
restricted to the open datasets used in this project.

Usage (inside the lightning3 env, from any directory):
  python preprocess.py --raw /l/users/.../data/raw --out /l/users/.../data/proc --datasets ptbxl cpsc2018
"""
import argparse
import sys
from pathlib import Path

BENCH = Path("/l/users/polina.kleidman/ecg-fm-ood/ecg-fm-benchmarking/code")
sys.path.insert(0, str(BENCH))

from clinical_ts.utils.ecg_utils import (  # noqa: E402
    prepare_data_ptb_xl, prepare_ptbv2, prepare_data_ningbo, prepare_data_cpsc2018,
    prepare_data_cpsc_extra, prepare_data_georgia, prepare_data_sph,
    prepare_data_ribeiro_full, prepare_data_chapman,
)
from clinical_ts.data.time_series_dataset_utils import reformat_as_memmap  # noqa: E402

CHANNEL_ITOS = "canonical"

# name -> (raw subdir, out subdir, fs, prepare callable(data_path, target_folder))
DATASETS = {
    "ptbxl":      ("ptb-xl",   "ptb-xl/records500", 500, lambda d, t: prepare_data_ptb_xl(data_path=d, target_folder=t)),
    "ptb":        ("ptb",      "ptb",               1000, lambda d, t: prepare_ptbv2(data_path=d, target_folder=t)),
    "ningbo":     ("ningbo",   "ningbo",            500, lambda d, t: prepare_data_ningbo(data_path=d, target_folder=t)),
    "cpsc2018":   ("cpsc2018", "cpsc2018",          500, lambda d, t: prepare_data_cpsc2018(data_path=d, target_folder=t)),
    "cpsc_extra": ("cpsc_extra", "cpsc_extra",      500, lambda d, t: prepare_data_cpsc_extra(data_path=d, target_folder=t)),
    "georgia":    ("georgia",  "georgia",           500, lambda d, t: prepare_data_georgia(data_path=d, target_folder=t)),
    "sph":        ("sph",      "sph",               500, lambda d, t: prepare_data_sph(data_path=d, target_folder=t)),
    "code15":     ("code15",   "code15",            400, lambda d, t: prepare_data_ribeiro_full(data_path=d, code15=True, target_folder=t)),
    "chapman":    ("chapman",  "chapman",           500, lambda d, t: prepare_data_chapman(data_path=d, denoised=False, target_folder=t)),
}


def run(name: str, raw: Path, out: Path) -> None:
    sub_raw, sub_out, fs, prep = DATASETS[name]
    data_path, target = raw / sub_raw, out / sub_out
    if (target / "memmap_meta.npz").exists() or (target / "memmap.npy").exists():
        print(f"[{name}] memmap exists, skipping"); return
    target.mkdir(parents=True, exist_ok=True)
    print(f"[{name}] prepare from {data_path} -> {target}", flush=True)
    df, _, _, _ = prep(data_path, target)
    print(f"[{name}] {len(df)} records; reformat as memmap (fs={fs})", flush=True)
    reformat_as_memmap(df=df, target_filename=target / "memmap.npy", fs=fs,
                       channel_itos=CHANNEL_ITOS, data_folder=target)
    print(f"[{name}] done", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=Path("/l/users/polina.kleidman/ecg-fm-ood/data/raw"))
    ap.add_argument("--out", type=Path, default=Path("/l/users/polina.kleidman/ecg-fm-ood/data/proc"))
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    a = ap.parse_args()
    for n in a.datasets:
        try:
            run(n, a.raw, a.out)
        except Exception as e:  # keep going, report at the end
            print(f"[{n}] FAILED: {type(e).__name__}: {e}", flush=True)
