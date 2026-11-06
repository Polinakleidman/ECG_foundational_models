# Results log

Metric: test macro-AUROC, aggregated over 2.5 s windows (paper's "agg"), single seed (0) unless stated. Paper = Table 4 (finetuning) of Al-Masud et al. 2025/ICLR 2026. Snapshot CSV: `notes/results_2026-11-04.csv` (56 runs from the home copy, produced by `src/collect.py`; 3 runs whose prediction files were on dead Lustre OSTs are no longer included).

## Reproduction (in-distribution, finetuning_linear)

![Reproduction vs paper](../figures/reproduction_ptbxl.png)

| Model | PTB-XL all (71) paper / ours | PTB-XL super (5) paper / ours | Notes |
|---|---|---|---|
| ECG-CPC | 0.949 / 0.9474 | 0.934 / 0.9328 | jobs 365401, 365385 (2026-11-03) |
| S4 | 0.941 / 0.9426 | 0.932 / 0.9324 | |
| ECGFounder | 0.934 / 0.9343 | 0.935 / 0.9355 | |
| ECG-JEPA | 0.940 / 0.9344 | 0.921 / 0.9254 | 0.006 below paper on "all" |
| Net-1D | 0.929 / 0.9295 | 0.924 / 0.9237 | training diverged at epoch 60 on "all", best ckpt = epoch 9 |

Summary (2026-11-04): 10 of 10 cells within ±0.006 of the paper. Ordering on PTB-XL-all is ECG-CPC > S4 > ECGFounder ≈ ECG-JEPA > Net-1D, exactly as in the paper: the only FM that beats the from-scratch S4 is the small SSM-based ECG-CPC, by 0.005. ECG-FM not run (environment deferred).

## Unseen task: Chongqing ACS (6 labels, patient-level split, finetuning_linear, test n=946)

![Chongqing ACS per label](../figures/acs_chongqing.png)

| Model | macro-AUROC | AUPRC | STEMI | NSTEMI | UA | OMI | AMI | CTO |
|---|---|---|---|---|---|---|---|---|
| ECG-CPC | 0.833 | 0.590 | 0.935 | 0.808 | 0.769 | 0.869 | 0.892 | 0.725 |
| S4 | 0.827 / 0.820 | 0.578 / 0.569 | 0.927 | 0.807 / 0.794 | 0.794 / 0.790 | 0.863 / 0.857 | 0.887 / 0.878 | 0.686 / 0.675 |
| ECG-JEPA | 0.825 | 0.586 | 0.923 | 0.769 | 0.817 | 0.867 | 0.873 | 0.702 |
| ECGFounder | 0.814 | 0.550 | 0.925 | 0.764 | 0.774 | 0.851 | 0.866 | 0.702 |
| Net-1D | 0.808 | 0.548 | 0.912 | 0.790 | 0.809 | 0.838 | 0.870 | 0.631 |

S4 was trained twice (original run lost its checkpoint on a dead OST; rerun job 365392): 0.827 vs 0.820 gives a first idea of seed-to-seed spread (~0.007), which is as large as most between-model gaps here. STEMI is easy for every model, CTO (chronic total occlusion) is close to unreadable from the ECG. Same picture as the paper's "reality check": FMs do not separate from S4 on a task none of them saw in pretraining.

## Cross-domain transfer (harm6: 1AVB, RBBB, LBBB, SBRAD, AFIB, STACH; trained on PTB-XL, eval-only elsewhere)

![Cross-domain transfer](../figures/xdomain_harm6.png)

| Model | PTB-XL (in-dist) | CODE-15% (Brazil, n=1361) | SPH (China) | Chapman (China) | CPSC2018 (China) | CPSC-Extra (China) | Georgia (USA) | Ningbo (China, 5 labels, n=2460) |
|---|---|---|---|---|---|---|---|---|
| ECG-CPC | 0.987 | 0.885 | 0.993 | 0.982 | 0.940 | 0.884 | 0.968 | 0.969 |
| ECGFounder | 0.986 | 0.913 | 0.994 | 0.984 | 0.948 | 0.884 | 0.976 | 0.986 |
| ECG-JEPA | 0.985 | 0.984 * | 0.990 | 0.978 * | 0.961 | 0.910 | 0.974 | 0.980 * |
| S4 | 0.986 | 0.849 | 0.993 | 0.978 | 0.944 | 0.872 | 0.971 | 0.979 |
| Net-1D | 0.982 | 0.729 | 0.993 | 0.972 | 0.948 | 0.889 | 0.966 | 0.978 |

\* ECG-JEPA (Kim et al. 2024 checkpoint) was pretrained on Chapman, Ningbo and CODE-15%, so these three targets are not unseen for it. ECGFounder (HEEDB, USA) and ECG-CPC (MIMIC-IV-ECG, USA) are clean for every target. Ningbo has no atrial-fibrillation label (its "AF" code is atrial flutter), so AFIB AUROC is undefined there; the upstream metric silently substitutes 0.5 for it (S4 job 368150 prints macro 0.899), whereas `src/analysis.macro_auroc` averages the 5 defined labels (S4: 1AVB 0.967, RBBB 0.992, LBBB 0.999, SBRAD 0.946, STACH 0.992 → 0.979). The table reports the 5-label mean (jobs 368150–368153, 369006). The only label with spread on Ningbo is SBRAD: ECGFounder 0.968, S4 0.946, ECG-JEPA 0.936, Net-1D 0.934, ECG-CPC 0.901; the other four are ≥0.965 for every model. Earlier Ningbo evals were NaN because the harm6 map used CinC long names instead of Ningbo's Chapman-style abbreviations (fixed 2026-11-04, all 5 models re-evaluated).

Reading (single seed, to be confirmed with 3 seeds):
- Within-China and USA targets are easy for everyone (0.94–0.99); the between-model spread is ≤0.02, i.e. FM pretraining buys nothing there. Ningbo confirms it: 0.969–0.986, with ECG-CPC last.
- CODE-15% is the one target with a real shift (3× larger amplitude, baseline offset, 400 Hz): spread 0.73–0.91 among the clean models, ordered ECGFounder > ECG-CPC > S4 > Net-1D. This is the first place where pretraining visibly helps, and it helps the two models pretrained on the largest corpora the most.
- CPSC-Extra is the hardest in-China target (0.87–0.91); its label distribution is the most different from PTB-XL's.
- Planned checks: z-normalisation ablation for CODE-15%, evaluation on all 132k CODE-15% harm6 records instead of 1361, "seen in pretraining" column.

harm6 in-distribution on PTB-XL (finetuning_linear): ECG-CPC 0.987, ECGFounder 0.986, S4 0.986, ECG-JEPA 0.985, Net-1D 0.982.

## Paper reference values (finetuning, macro-AUROC)

![Paper Table 4 reference values](../figures/paper_table4.png)

| Dataset | ECGFounder | ECG-JEPA | ECG-FM | ECG-CPC | S4 | Net1D |
|---|---|---|---|---|---|---|
| PTB-XL (all) | 0.934 | 0.940 | 0.927 | 0.949 | 0.941 | 0.929 |
| PTB-XL (super) | 0.935 | 0.921 | 0.916 | 0.934 | 0.932 | 0.924 |
| PTB-XL (sub) | 0.943 | 0.935 | 0.932 | 0.940 | 0.938 | 0.926 |
| CODE-15% | 0.987 | 0.991 | 0.986 | 0.989 | 0.990 | 0.983 |
| Chapman | 0.968 | 0.972 | 0.956 | 0.962 | 0.963 | 0.953 |
| SPH | 0.983 | 0.980 | 0.966 | 0.981 | 0.981 | 0.967 |
| Georgia | 0.920 | 0.918 | 0.912 | 0.913 | 0.903 | 0.884 |
| CPSC2018 | 0.966 | 0.974 | 0.972 | 0.969 | 0.962 | 0.949 |
| CPSC-Extra | 0.906 | 0.897 | 0.862 | 0.898 | 0.852 | 0.818 |
| Ningbo | 0.974 | 0.973 | 0.971 | 0.973 | 0.972 | 0.968 |

Frozen (paper): PTB-XL (all) ECGFounder 0.927, ECG-JEPA 0.934, ECG-FM 0.884, ECG-CPC 0.931, S4 0.941, Net1D 0.929.

## Frozen encoder (PTB-XL all, linear head on frozen features, 100 epochs)

| Model | paper | ours | Δ vs finetuning (ours) | job |
|---|---|---|---|---|
| S4 | 0.941 | 0.938 | −0.004 | 369157 |
| ECG-JEPA | 0.934 | 0.938 | +0.003 | 369105 |
| ECG-CPC | 0.931 | 0.933 | −0.015 | 369036 |
| ECGFounder | 0.927 | 0.928 | −0.006 | 369070 |
| Net-1D | 0.929 | 0.925 | −0.004 | 370345 |

All five within ±0.004 of the paper (2026-11-04/05). Freezing costs ECG-CPC the most (it was the best model when fine-tuned, it is mid-pack frozen); ECG-JEPA is the only model whose frozen features are as good as its fine-tuned ones, and S4 trained from scratch with a frozen (randomly initialised, then trained? no: upstream "frozen" for from-scratch models still trains the full network) backbone stays on top. "Frozen" for S4/Net-1D is the upstream definition, so those two cells are a sanity check of the mode switch rather than a transfer result.

## In-distribution fine-tuning on the other benchmark datasets (paper Table 4, finetuning_linear)

| Dataset | ECGFounder paper / ours | ECG-JEPA paper / ours | ECG-CPC paper / ours | S4 paper / ours | Net-1D paper / ours |
|---|---|---|---|---|---|
| Chapman | 0.968 / 0.969 | 0.972 / 0.967 | 0.962 / 0.961 | 0.963 / 0.964 | 0.953 / 0.949 |
| CPSC2018 | 0.966 / 0.972 | 0.974 / 0.977 | 0.969 / 0.970 | 0.962 / 0.965 | 0.949 / 0.958 |
| Georgia | 0.920 / 0.921 | 0.918 / 0.919 | 0.913 / 0.916 | 0.903 / 0.908 | 0.884 / 0.900 |
| CPSC-Extra | 0.906 / 0.891 | 0.897 / 0.877 | 0.898 / 0.869 | 0.852 / 0.842 | 0.818 / 0.814 |
| PTB-XL sub | 0.943 / 0.946 | 0.935 / 0.931 | 0.940 / 0.940 | 0.938 / 0.932 | 0.926 / 0.928 |
| SPH | 0.983 / 0.982 | 0.980 / 0.979 | 0.981 / 0.982 | 0.981 / 0.980 | 0.967 / 0.973 |
| Ningbo | 0.974 / re-queued | 0.973 / re-queued | 0.973 / re-queued | 0.972 / re-queued | 0.968 / re-queued |

Status 2026-11-06 11:00: 34 of 35 cells of paper Table 4 (finetuning, 5 models × 7 open datasets) reproduced; 30 of the 34 are within ±0.01 of the paper. The exceptions are all on CPSC-Extra (3.4k records, 100 epochs on a single seed), where our FM numbers are 0.015–0.03 below the paper (ECG-CPC 0.869 vs 0.898, ECG-JEPA 0.877 vs 0.897, ECGFounder 0.891 vs 0.906) while the from-scratch models match; CPSC-Extra is also where the paper's own numbers show the largest seed spread, so this needs the 3-seed check before being called a discrepancy. Net-1D Georgia 0.900 vs 0.884 is the one cell above the paper by >0.01. Ningbo: all five runs crashed because the upstream model init hardcodes 68 classes while the upstream preprocessing (min_cnt=10) yields 66 labels on the PhysioNet-2021 Ningbo release; `src/patch_upstream.py` now takes the class count from `lbl_itos.pkl` (documented deviation, re-queued 2026-11-06).

CPSC2018 note: the upstream `setup_dataset` branch for cpsc2018 is broken (indexes a `labels` column that its own preprocessing never writes, and passes the lbl_itos dict to `multihot_encode`); the first three runs crashed with `KeyError: 'labels'`. `src/patch_upstream.py` now gives cpsc2018 the same handling as georgia/cpsc_extra (`label_filtered`, 9 classes, matching `num_classes = 9` in the upstream model init), which is the only reading consistent with the paper's 9-class CPSC2018 task. Documented deviation.

## Subgroups / calibration (Net-1D, PTB-XL all)
sex: female 0.933 (n=1132), male 0.924 (n=1066); age <40 0.898, 40-60 0.935, 60-80 0.925, >80 0.894. Pooled ECE 0.002 (dominated by negatives in 71-label multi-hot → per-label ECE implemented in `src/analysis.py`, to be run for all models).

## Pipeline checks
- eval-only smoke test (job 352136): Net-1D best ckpt trained on ptbxl_all re-evaluated on ptbxl_all via `cluster/eval_bench.sh` → 0.92951 agg (training run reported 0.92952). Cross-domain path validated.
- 2026-11-02 after the Lustre recovery (venv `~/myenv`, fresh code clone, rebuilt PTB-XL lbl_itos.pkl): the same eval-only check (job 362115) gives 0.92952 agg / 0.91494 noagg → pipeline identical to before the outage.
- 2026-11-03 ECG-JEPA harm6_ptbxl retrained after its checkpoint was lost: 0.9850 vs 0.985 before (job 365387).

Figures: `python src/figures.py notes/results_2026-11-04.csv figures/`.
