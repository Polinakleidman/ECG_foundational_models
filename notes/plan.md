# Working plan and decisions

## How the benchmark code works (read 2026-10-29)
- Entry point: `code/main_lite.py` (Lightning). `run.sh` builds args per `MODEL` x `DATASET` x `EVAL_MODE`.
- Data: each dataset is preprocessed once with `preprocess_ecg_dataset.ipynb` into `<target>/memmap.npy` + `df_memmap.pkl` (`prepare_data_*` in `clinical_ts/utils/ecg_utils.py`, then `reformat_as_memmap`). Signals stored as (L, 12) float at the dataset fs; the model resamples to `--fs-model`.
- Splits: `strat_fold` column. train = fold < max-1, val = max-1, test = max (10 folds for most sets, 100 for CODE-15%).
- Labels: `main_lite_ecg.py::setup_dataset` picks a label column per `--finetune-dataset` and multi-hot encodes. `num_classes` is hard-coded there.
- Eval: macro AUROC with 1000x bootstrap on test; `--export-predictions` dumps npz (preds, targs) per test set; `--eval-only <ckpt>` runs `trainer.test` on the dataset given by `--data/--finetune-dataset` → this is the hook for cross-domain evaluation (train on A, eval-only on B).
- Finetuning recipe: AdamW lr 1e-3, wd 1e-3, layer-wise lr factors (head / top / bottom = 1, 0.1, 0.01), 2.5 s crops, test-time averaging over windows, batch 64, up to 100 epochs, best checkpoint by val AUROC.

## Harmonized 6-label vocabulary (= CODE-15% label set)
| Label | PTB-XL scp | CODE-15% / CODE-test | CinC-2021 SNOMED (CPSC, CPSC-Extra, Georgia, Ningbo) | Chapman (Diagnostics.xlsx) | SPH (AHA) |
|---|---|---|---|---|---|
| 1AVB | 1AVB | 1dAVb | 270492004 | Beat: 1AVB | TBD from dictionary |
| RBBB | CRBBB | RBBB | 59118001, 713427006 (complete) | Beat: RBBB | TBD |
| LBBB | CLBBB | LBBB | 164909002 | Beat: LBBB | TBD |
| SBRAD | SBRAD | SB | 426177001 | Rhythm: SB | TBD |
| AFIB | AFIB | AF | 164889003 | Rhythm: AFIB | TBD |
| STACH | STACH | ST | 427084000 | Rhythm: ST | TBD |

Open questions: incomplete RBBB/LBBB (713426002 / 251120003) → exclude (not in CODE definition). PTB-XL likelihood threshold: benchmark uses all scp keys regardless of likelihood → keep for comparability. Verify SPH AHA codes against the "diagnostic statement dictionary" article once downloaded.

Implementation: add `harm6_<dataset>` cases to `main_lite_ecg.py` (num_classes=6) that map the dataset's label column to the 6-vector; keep everything else identical to the paper.

## Experiment matrix
1. Reproduction (in-distribution): {ecg-cpc, ecg_founder, ecg_jepa, s4, net1d} x {ptbxl_all, ptbxl_super, code15_diag, chapman, sph, georgia, cpsc2018} x {finetuning_linear, frozen}. ECG-FM needs the separate fairseq env → later.
2. Cross-domain (harm6): train on {ptbxl, code15, sph, chapman}, eval-only on all others. 3 seeds for the headline cells.
3. Unseen tasks: Chongqing ACS (labels: STEMI/NSTEMI/UA/OMI/location), Chagas (CODE-15% weak labels + SaMi-Trop positives; test on SaMi-Trop hold-out + PTB-XL negatives as in the Challenge).
4. Label efficiency under shift: train on PTB-XL harm6 subsets 1/1 … 1/128, test on CODE-15% harm6 (and in-distribution PTB-XL for reference). Reuse `--label-ratio` + `stratified_subset`.
5. Calibration (ECE, reliability curves) + subgroup AUROC by sex and age bins from exported predictions (`src/analysis/`).

## Cluster
- Submit: `sbatch --partition=cscc-gpu-p --qos=cscc-gpu-qos` (12 h cap, 1-4 GPUs per node). `long`/gpu-12 is not available to this account.
- sbatch submit filter rejects scripts containing monitoring-like commands (`nvidia-smi`, `tail`): keep job scripts free of them.
- Paths: project `/l/users/polina.kleidman/ecg-fm-ood/`, raw data `data/raw/`, preprocessed `data/proc/`, checkpoints `checkpoints/`, env `/l/users/polina.kleidman/envs/lightning3` (micromamba).

## Log
- 2026-10-29: proposal PDF written; cluster probed; download job 351750 and env job 351755 submitted.
