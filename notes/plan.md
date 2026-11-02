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
| 1AVB | 1AVB | 1dAVb | 270492004 | Beat: 1AVB | 82 Prolonged PR interval |
| RBBB | CRBBB | RBBB | 59118001, 713427006 (complete) | Beat: RBBB | 106 (105 = incomplete, excluded) |
| LBBB | CLBBB | LBBB | 164909002 | Beat: LBBB | 104 |
| SBRAD | SBRAD | SB | 426177001 | Rhythm: SB | 22 |
| AFIB | AFIB | AF | 164889003 | Rhythm: AFIB | 50 |
| STACH | STACH | ST | 427084000 | Rhythm: ST | 21 |

Open questions: incomplete RBBB/LBBB (713426002 / 251120003) → exclude (not in CODE definition). PTB-XL likelihood threshold: benchmark uses all scp keys regardless of likelihood → keep for comparability. SPH codes verified against code.csv (2026-10-29). Implemented in `src/harm6.py`; upstream patched by `src/patch_upstream.py`.

Implementation: add `harm6_<dataset>` cases to `main_lite_ecg.py` (num_classes=6) that map the dataset's label column to the 6-vector; keep everything else identical to the paper.

## Experiment matrix
1. Reproduction (in-distribution): {ecg-cpc, ecg_founder, ecg_jepa, s4, net1d} x {ptbxl_all, ptbxl_super, code15_diag, chapman, sph, georgia, cpsc2018} x {finetuning_linear, frozen}. ECG-FM needs the separate fairseq env → later.
2. Cross-domain (harm6): train on {ptbxl, code15, sph, chapman}, eval-only on all others. 3 seeds for the headline cells.
3. Unseen tasks: Chongqing ACS (labels: STEMI/NSTEMI/UA/OMI/location), Chagas (CODE-15% weak labels + SaMi-Trop positives; test on SaMi-Trop hold-out + PTB-XL negatives as in the Challenge).
4. Label efficiency under shift: train on PTB-XL harm6 subsets 1/1 … 1/128, test on CODE-15% harm6 (and in-distribution PTB-XL for reference). Reuse `--label-ratio` + `stratified_subset`.
5. Calibration (ECE, reliability curves) + subgroup AUROC by sex and age bins from exported predictions (`src/analysis/`).

## Dataset facts learned
- Chongqing ACS (Sci Data 2026, figshare CC0): raw ECGs are WFDB pairs (.dat + .hea) in `ECG_row_data`, 10 s, 500 Hz, 12 leads (paper lists I, II, III, aVL, aVR, aVF, V1-V6; check .hea), single device (Mecg-300). `.med` = MedEx median beat, 12 x 500 int16 interleaved. Labels from discharge diagnosis + angiography. `CSV/train.csv` has 17,960 ECGs from 17,018 patients with labels (STEMI 1,442; NSTEMI 1,235; UA 6,213; OMI 1,151; AMI 2,679; plus PCI/CTO/culprit-vessel columns); `CSV/test.csv` (1,995) has NO labels → make our own patient-level split from train.csv. Signals: `ECG_row_data` (.dat) and `ECG_median_data` (.med).
- SaMi-Trop: 1,631 ECGs, all Chagas-positive (exams.csv: age, is_male, normal_ecg, death, timey). CODE-15%: 345,779 ECGs, exams.csv has the 6 labels + patient_id + trace_file.
- CinC-2021 download: ~4 files/s per 24 threads → Ningbo (~70k files) takes hours.

## Cluster
- Submit: `sbatch --partition=cscc-gpu-p --qos=cscc-gpu-qos` (12 h cap, 1-4 GPUs per node). `long`/gpu-12 is not available to this account.
- sbatch submit filter rejects scripts containing monitoring-like commands (`nvidia-smi`, `tail`): keep job scripts free of them.
- Paths: project `/l/users/polina.kleidman/ecg-fm-ood/`, raw data `data/raw/`, preprocessed `data/proc/`, checkpoints `checkpoints/`, env `/l/users/polina.kleidman/envs/lightning3` (micromamba).

## Log
- 2026-10-29: proposal PDF written; cluster probed; download job 351750 and env job 351755 submitted.
- 2026-10-29 (later): env fixes: `setuptools<80` (fastai needs pkg_resources), `pykeops==2.3 keopscore==2.3` + `module load nvidia/cuda/12.0` (S4 cauchy kernel; without it `NameError: Genred`). QoS limits found: 4 submitted GPU jobs per user (cscc-gpu-qos), 3 running CPU jobs. Queue runner on login node (`cluster/queue_runner.sh`, pid in logs/runner.pid) feeds `cluster/queue.txt`. CPC checkpoint yaml `trainer.pretrained` must point to the real ckpt path. SPH `records.tar.gz` is a plain tar. Chongqing WFDB headers: 500 Hz, 5000 samples, gain 1000/mV, leads I II III aVR aVL aVF V1-V6. Net-1D on PTB-XL reaches val AUROC 0.926 by epoch 9.
- 2026-10-30 morning: 16 training runs finished overnight (net1d/s4/ecg_founder/ecg_jepa × ptbxl_all/ptbxl_super/harm6_ptbxl/acs_chongqing); first cross-domain evals harm6_ptbxl→code15/sph submitted by runner. CPC runs failed because `clinical_ts/models/conf/data/ecg_ptbxl.yaml` had the placeholder `/path/to/ptb-xl/records500` → fixed, re-queued. Chapman/CPSC preprocessing failed (openpyxl missing) → installed, resubmitted with georgia. Ningbo download hit the 12 h limit at 16,315/34,922 records → `download_data.sh` resubmitted (idempotent). VPN/ssh drops kill long ssh commands: run multi-step cluster maintenance as detached scripts (`cluster/fix_morning.sh` pattern, nohup + log) and poll the log.
- analysis.py: added `per_label_ece` (macro over labels with ≥1 positive), `sens_spec`, `threshold_at_specificity` for the Chagas evaluation (threshold chosen on PTB-XL negatives / CODE-15% val, applied to SaMi-Trop).
- 2026-11-02: Lustre fault on DANA: OST0009 and OST000a return I/O error (lfs check osts); any read of a file striped there hangs in D state on login and compute nodes. Affected (lfs find --ost 9 --ost 10): envs/lightning3 2,373/66,267 files (incl. os.py → python cannot start), tools 270, ecg-fm-benchmarking 201, data/raw 10,503/296,356, data/proc 1 (ptb-xl lbl_itos.pkl), outputs 7, checkpoints 0. Nothing ran since 2026-10-30 ~15:05 (last runner submissions: cpc acs_chongqing ×2, cpc harm6_ptbxl, cpc ptbxl_super). Email drafted: notes/email_hpc_lustre.md. Fallback if OSTs stay down: rebuild env + re-clone code in a directory pinned to a healthy OST (`lfs setstripe -o 36 DIR`), re-download only the affected raw files.
- 2026-11-02 inventory of files on OST 9/10 (unreadable): tools/bin/micromamba itself (OST 9) → `micromamba run` hangs before python starts. data/raw per source: ptb-xl 3100, ningbo 2505, chongqing_acs 2150, sph 903, georgia 707, cpsc2018 479, chapman 358, cpsc_extra 250, ptb 50, samitrop 1; no large archives affected (code15 hdf5, sph tar fine). outputs affected: ecg_jepa_multiblock_harm6_ptbxl_s0 best_model.ckpt, s4_acs_chongqing_s0 best_model.ckpt + hparams.yaml (both need retraining if OSTs are not restored), ecg_founder_ptbxl_all last.ckpt, 2 tfevents, the smoke-test npz. data/proc: only ptb-xl lbl_itos.pkl. Job 362021 (env rebuild) cancelled and runner stopped at the user's request; user is checking the environment manually.
- 2026-11-02 (afternoon) recovery without admins: user built a venv `~/myenv` (python 3.12.3, torch 2.7.1+cu126) in home (NFS, unaffected); all cluster scripts now `source /home/polina.kleidman/myenv/bin/activate`. Pickles written by python 3.13 need `pathlib._local` → `.pth` shim `zz_pathlib_local_shim.pth` in the venv site-packages. New Lustre files are NOT fully excluded from OST 9/10 (7 of 153 files of a fresh clone landed there) → directories pinned with `lfs setstripe -o <ost>`: ecg-fm-benchmarking (fresh clone, OST 43, patched + yaml fix), outputs/checkpoints (36), data/proc (39), logs (40), data/raw (2). Old clone kept as ecg-fm-benchmarking.bad. PTB-XL lbl_itos.pkl rebuilt from df_memmap.pkl (sorted unique labels per column, numeric columns verified identical). Runs with unreadable ckpts moved to outputs/bad_ost (ecg_jepa harm6_ptbxl, s4 acs_chongqing → retrain). Still to do: re-download raw per-record files on OST 9/10 before preprocessing CinC/Chapman/Chongqing.
- 2026-11-02 evening: smoke test passed (0.92952, identical). Runner restarted; CPC ×4 submitted (362173–362176). Raw repair job 362129 running, preprocessing 362130 (chapman/cpsc/georgia) and 362131 (ningbo) queued after it. Queue also holds retrains of ecg_jepa harm6_ptbxl and s4 acs_chongqing and the 27 cross-domain evals waiting for data.
- 2026-11-02 cross-domain caveats found: (1) CODE-15% signal scale differs: per-lead std ≈ 0.35–0.42 vs 0.10–0.15 for PTB-XL/SPH and a nonzero baseline offset (lead III mean −0.11) → amplitude/offset shift, not just population shift; models trained on PTB-XL without normalization (benchmark default `--normalize False`) see out-of-range inputs. Follow-ups: per-record z-normalization at eval time as an ablation; check units in the CODE hdf5 (mV?). (2) The ECG-JEPA checkpoint used by the benchmark (Kim 2024, multiblock_epoch100.pth) was self-supervised-pretrained on Chapman + Ningbo + CODE-15% → CODE-15%, Chapman and Ningbo are NOT unseen for ECG-JEPA; its 0.984 on CODE-15% is "pretraining-domain" transfer. ECGFounder (Harvard-Emory, USA) and ECG-CPC (MIMIC-IV-ECG, USA) are clean for all our targets. Report both explicitly; plan a "seen-in-pretraining" column in the results table.
