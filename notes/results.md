# Results log

Metric: test macro-AUROC, aggregated over 2.5 s windows (paper's "agg"), single seed (0) unless stated. Paper = Table 4 (finetuning) of Al-Masud et al. 2025/ICLR 2026. Snapshot CSV: `notes/results_2026-11-09.csv` (110 runs, produced by `src/collect.py` on the home copy; earlier snapshots `results_2026-11-04.csv` and `results_2026-11-08.csv` are kept).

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

Means over independent repetitions (three runs for ECG-CPC, S4, ECGFounder; two for ECG-JEPA and Net-1D, whose third runs are queued, 2026-11-09). Individual macro-AUROC values in brackets.

| Model | macro-AUROC (runs) | AUPRC | STEMI | NSTEMI | UA | OMI | AMI | CTO |
|---|---|---|---|---|---|---|---|---|
| ECG-CPC | 0.832 (0.833, 0.836, 0.828) | 0.587 | 0.933 | 0.808 | 0.767 | 0.868 | 0.892 | 0.724 |
| ECG-JEPA | 0.825 (0.825, 0.824) | 0.586 | 0.923 | 0.778 | 0.797 | 0.871 | 0.877 | 0.700 |
| S4 | 0.823 (0.820, 0.821, 0.826) | 0.575 | 0.927 | 0.804 | 0.783 | 0.861 | 0.883 | 0.678 |
| ECGFounder | 0.813 (0.814, 0.812, 0.814) | 0.554 | 0.925 | 0.757 | 0.767 | 0.853 | 0.865 | 0.712 |
| Net-1D | 0.807 (0.808, 0.805) | 0.548 | 0.911 | 0.779 | 0.821 | 0.837 | 0.867 | 0.627 |

Run-to-run spread on the macro-AUROC is ≤ 0.008 (range) for every model, so the ranking ECG-CPC > ECG-JEPA ≈ S4 > ECGFounder > Net-1D is stable; the gaps between neighbours (0.002–0.010) are nevertheless smaller than the ±0.02 bootstrap CI of a single run (see the calibration section). (An earlier S4 run whose checkpoint was lost on a dead OST scored 0.827, i.e. seed spread for S4 can reach 0.007.) STEMI is easy for every model, CTO (chronic total occlusion) is close to unreadable from the ECG. Same picture as the paper's "reality check": FMs do not separate from S4 on a task none of them saw in pretraining.

## Cross-domain transfer (harm6: 1AVB, RBBB, LBBB, SBRAD, AFIB, STACH; trained on PTB-XL, eval-only elsewhere)

![Cross-domain transfer](../figures/xdomain_harm6.png)

Mean over the finished independent repetitions (individual runs in brackets, run 0 first; 2026-11-11, runs 2–3 still being evaluated).

| Model | PTB-XL (in-dist) | CODE-15% (Brazil, n=1361) | SPH (China) | Chapman (China) | CPSC2018 (China) | CPSC-Extra (China) | Georgia (USA) | Ningbo (China, 5 labels, n=2460) |
|---|---|---|---|---|---|---|---|---|
| ECG-CPC | 0.987 (0.987, 0.987, 0.987) | 0.887 (0.885, 0.889) | 0.992 (0.993, 0.992, 0.992) | 0.984 (0.982, 0.986) | 0.942 (0.940, 0.944) | 0.886 (0.884, 0.888) | 0.969 (0.968, 0.969) | 0.969 (0.969, 0.969) |
| ECGFounder | 0.986 (0.986, 0.986, 0.986) | 0.915 (0.913, 0.916) | 0.994 (0.994, 0.994) | 0.981 (0.984, 0.977) | 0.948 (0.948, 0.948) | 0.885 (0.884, 0.887) | 0.976 (0.976, 0.976) | 0.986 (0.986, 0.987) |
| ECG-JEPA | 0.986 (0.985, 0.986, 0.986) | 0.984 * (0.984, 0.985) | 0.991 (0.990, 0.993) | 0.982 * (0.978, 0.986) | 0.954 (0.961, 0.948) | 0.903 (0.910, 0.896) | 0.974 (0.974, 0.975) | 0.982 * (0.980, 0.983) |
| S4 | 0.986 (0.986, 0.986, 0.985) | 0.808 (0.849, 0.768) | 0.993 (0.993, 0.993) | 0.980 (0.979, 0.981) | 0.941 (0.944, 0.939) | 0.860 (0.872, 0.849) | 0.970 (0.971, 0.969) | 0.978 (0.979, 0.978) |
| Net-1D | 0.982 (0.982, 0.984, 0.982) | 0.705 (0.729, 0.681) | 0.993 (0.993, 0.994) | 0.977 (0.972, 0.983) | 0.946 (0.948, 0.945) | 0.887 (0.889, 0.884) | 0.969 (0.966, 0.972) | 0.982 (0.978, 0.986) |
| *seen in pretraining by* | – | ECG-JEPA | – | ECG-JEPA | – | – | – | ECG-JEPA |

\* ECG-JEPA (Kim et al. 2024 checkpoint) was pretrained on Chapman, Ningbo and CODE-15%, so these three targets are not unseen for it. ECGFounder (HEEDB, USA) and ECG-CPC (MIMIC-IV-ECG, USA) are clean for every target. Ningbo has no atrial-fibrillation label (its "AF" code is atrial flutter), so AFIB AUROC is undefined there; the upstream metric silently substitutes 0.5 for it (S4 job 368150 prints macro 0.899), whereas `src/analysis.macro_auroc` averages the 5 defined labels (S4: 1AVB 0.967, RBBB 0.992, LBBB 0.999, SBRAD 0.946, STACH 0.992 → 0.979). The table reports the 5-label mean (jobs 368150–368153, 369006). The only label with spread on Ningbo is SBRAD: ECGFounder 0.968, S4 0.946, ECG-JEPA 0.936, Net-1D 0.934, ECG-CPC 0.901; the other four are ≥0.965 for every model. Earlier Ningbo evals were NaN because the harm6 map used CinC long names instead of Ningbo's Chapman-style abbreviations (fixed 2026-11-04, all 5 models re-evaluated).

Reading (updated 2026-11-11 with the second repetition): the foundation models are stable under shift (run-to-run range ≤ 0.004 on CODE-15% for ECG-CPC, ECGFounder, ECG-JEPA), the from-scratch models are not: S4 0.849 → 0.768 (range 0.081) and Net-1D 0.729 → 0.681 (0.048) on CODE-15%, while their in-distribution PTB-XL scores are identical to ±0.002. Repetition-to-repetition variance under shift is therefore itself a difference between pretrained and from-scratch models, and single-run cross-domain numbers for S4/Net-1D should not be over-read. Original single-seed reading:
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
| CPSC-Extra (3 runs) | 0.906 / 0.889 ± 0.001 | 0.897 / 0.883 ± 0.004 | 0.898 / 0.868 ± 0.001 | 0.852 / 0.846 ± 0.002 | 0.818 / 0.836 ± 0.015 |
| PTB-XL sub | 0.943 / 0.946 | 0.935 / 0.931 | 0.940 / 0.940 | 0.938 / 0.932 | 0.926 / 0.928 |
| SPH | 0.983 / 0.982 | 0.980 / 0.979 | 0.981 / 0.982 | 0.981 / 0.980 | 0.967 / 0.973 |
| Ningbo | 0.974 / 0.976 | 0.973 / 0.975 | 0.973 / 0.974 | 0.972 / 0.969 | 0.968 / 0.967 |

CPSC-Extra is the mean ± std over three independent runs (individual values: ECGFounder 0.891/0.889/0.887, ECG-JEPA 0.877/0.885/0.886, ECG-CPC 0.869/0.867/0.867, S4 0.842/0.848/0.847, Net-1D 0.814/0.848/0.845); all other rows are single runs.

Status 2026-11-09: all 35 cells of paper Table 4 (finetuning, 5 models × 7 open datasets) reproduced; 31 of 35 within ±0.01 of the paper. The exceptions are on CPSC-Extra (3.4k records) and Net-1D Georgia (0.900 vs 0.884). The CPSC-Extra three-run check (2026-11-08/09) shows the FM gap is systematic, not seed noise: run-to-run std is ≤0.004 for the FMs, yet ECG-CPC sits 0.030 below the paper (0.868 vs 0.898), ECG-JEPA 0.014 below (0.883 vs 0.897) and ECGFounder 0.017 below (0.889 vs 0.906), while S4 matches (0.846 vs 0.852) and Net-1D is now *above* the paper (0.836 vs 0.818; its first run, 0.814, was the one unstable repetition, range 0.034). Net effect: on CPSC-Extra the paper's FM-over-S4 margin (0.046–0.054) shrinks to 0.022–0.043 in our hands and the Net-1D–S4 gap closes. Possible causes we cannot settle from the released code: the paper's CPSC-Extra label filter/class count (we use the upstream default `min_cnt=10`), or a different number of repetitions behind the paper's CPSC-Extra cells. Reported as the one unresolved discrepancy of the reproduction. Ningbo: all five runs crashed because the upstream model init hardcodes 68 classes while the upstream preprocessing (min_cnt=10) yields 66 labels on the PhysioNet-2021 Ningbo release; `src/patch_upstream.py` now takes the class count from `lbl_itos.pkl` (documented deviation, re-queued 2026-11-06).

CPSC2018 note: the upstream `setup_dataset` branch for cpsc2018 is broken (indexes a `labels` column that its own preprocessing never writes, and passes the lbl_itos dict to `multihot_encode`); the first three runs crashed with `KeyError: 'labels'`. `src/patch_upstream.py` now gives cpsc2018 the same handling as georgia/cpsc_extra (`label_filtered`, 9 classes, matching `num_classes = 9` in the upstream model init), which is the only reading consistent with the paper's 9-class CPSC2018 task. Documented deviation.

## Calibration, confidence intervals and subgroups (all runs; `src/analysis.py --auto`, `notes/analysis_2026-11-09.csv`)

Per run: 95 % bootstrap CI of the macro-AUROC (200 resamples of test records), pooled ECE and macro ECE (ECE per label, averaged over labels with positives; 15 bins), and macro-AUROC per sex and age bin (<40, 40–60, 60–80, >80; bins with <50 test records dropped). Test metadata is aligned by replaying the upstream test-fold selection (all 110 runs aligned).

**PTB-XL all, fine-tuning (71 labels, n=2198; test age bins n=310/657/922/275).**

| Model | AUROC [95 % CI] | macro ECE | female | male | <40 | 40–60 | 60–80 | >80 |
|---|---|---|---|---|---|---|---|---|
| ECG-CPC | 0.947 [0.941, 0.953] | 0.010 | 0.947 | 0.945 | 0.934 | 0.945 | 0.946 | 0.907 |
| S4 | 0.943 [0.934, 0.949] | 0.010 | 0.945 | 0.940 | 0.930 | 0.942 | 0.937 | 0.910 |
| ECG-JEPA | 0.934 [0.925, 0.944] | 0.010 | 0.938 | 0.934 | 0.921 | 0.948 | 0.927 | 0.902 |
| ECGFounder | 0.934 [0.925, 0.944] | 0.008 | 0.941 | 0.927 | 0.925 | 0.954 | 0.926 | 0.903 |
| Net-1D | 0.930 [0.919, 0.938] | 0.009 | 0.933 | 0.924 | 0.898 | 0.936 | 0.926 | 0.894 |

CI half-widths are 0.005–0.010, so the S4/ECG-CPC vs ECGFounder/ECG-JEPA gap (≈0.01) is at the edge of significance on a single seed and the FM-vs-Net-1D gap is not significant for ECGFounder/ECG-JEPA. All models are well calibrated in distribution (macro ECE ≤ 0.010). Sex gap ≤ 0.014 (ECGFounder the largest). Patients >80 are the weakest group for every model (−0.03 to −0.04 vs the overall), <40 the second weakest; no model closes the age gap.

**harm6 in distribution (PTB-XL, 6 labels):** AUROC 0.982–0.987, macro ECE 0.007–0.010, sex gap ≤ 0.005, age-bin spread ≤ 0.015 for every model — the harmonised task is easy and fair in distribution.

![Calibration and sex gap under shift](../figures/shift_calibration.png)

**harm6 under shift: CODE-15% (n=1361, trained on PTB-XL, seed 0).**

| Model | AUROC [95 % CI] | macro ECE | worst-label ECE | female | male | <40 (n=450) | 40–60 | 60–80 | >80 (n=104) |
|---|---|---|---|---|---|---|---|---|---|
| ECG-JEPA * | 0.984 [0.974, 0.989] | 0.011 | STACH 0.016 | 0.990 | 0.978 | 0.993 | 0.972 | 0.984 | 0.962 |
| ECGFounder | 0.913 [0.889, 0.930] | **0.080** | AFIB 0.138 | 0.923 | 0.907 | 0.813 | 0.906 | 0.909 | 0.905 |
| ECG-CPC | 0.885 [0.851, 0.908] | 0.021 | LBBB 0.055 | **0.947** | **0.846** | 0.837 | 0.849 | 0.892 | 0.830 |
| S4 | 0.849 [0.798, 0.882] | 0.023 | AFIB 0.052 | 0.872 | 0.825 | 0.890 | 0.843 | 0.860 | 0.735 |
| Net-1D | 0.729 [0.672, 0.774] | 0.041 | LBBB 0.099 | 0.778 | 0.680 | 0.604 | 0.751 | 0.719 | 0.745 |

Three things appear under shift that are absent in distribution. (1) Calibration breaks for ECGFounder: its macro ECE rises from 0.007 to 0.080 (AFIB 0.138, every label ≥ 0.046) although its AUROC is the best among the clean models — its probabilities are systematically off on the Brazilian device/amplitude scale, while ECG-CPC and S4 stay at ECE ≈ 0.02. (2) A sex gap opens: ECG-CPC 0.947 (f) vs 0.846 (m), Net-1D 0.778 vs 0.680, S4 0.872 vs 0.825; the in-distribution gap for the same models is ≤ 0.005. (3) Age-group reliability diverges by model (ECGFounder loses most on <40, S4 and ECG-CPC on >80). The CIs on CODE-15% are wide (±0.02 to ±0.05) because only 1361 10-s records survive the upstream length cut, so ECGFounder vs ECG-CPC vs S4 are not separable on this single seed; the all-lengths evaluation (`harm6_code15all`, n≈3.4k) and seeds 1–2 are queued. \* ECG-JEPA saw CODE-15% in pretraining.

Other targets (macro ECE, seed 0): SPH 0.018–0.020, CPSC-Extra 0.023–0.032, Georgia 0.034–0.040, CPSC2018 0.052–0.070, Chapman 0.066–0.072, Ningbo 0.089–0.107 for all models — the two Chapman-family sets are the worst-calibrated targets for everyone, i.e. calibration under shift is a property of the target's label prevalence more than of the model, with the single exception of ECGFounder on CODE-15%.

**Chongqing ACS (n=946; 291 female / 655 male; age 40–60 n=227, 60–80 n=607, >80 n=95; <40 too small).** Macro ECE 0.089–0.104 for every model, driven by UA (unstable angina): ECE 0.27–0.40, the other five labels ≤ 0.09 — UA is both the least predictable label and the one where every model is over-confident. CIs are ±0.02, wider than every between-model gap, so the ranking on this task is not statistically resolved by one or two runs. Women are easier than men for every model and both runs (female 0.84–0.87 vs male 0.78–0.82, gap 0.04–0.07), and 40–60-year-olds are the hardest age group (0.75–0.80 vs 0.82–0.85 for 60–80).

## Pipeline checks
- eval-only smoke test (job 352136): Net-1D best ckpt trained on ptbxl_all re-evaluated on ptbxl_all via `cluster/eval_bench.sh` → 0.92951 agg (training run reported 0.92952). Cross-domain path validated.
- 2026-11-02 after the Lustre recovery (venv `~/myenv`, fresh code clone, rebuilt PTB-XL lbl_itos.pkl): the same eval-only check (job 362115) gives 0.92952 agg / 0.91494 noagg → pipeline identical to before the outage.
- 2026-11-03 ECG-JEPA harm6_ptbxl retrained after its checkpoint was lost: 0.9850 vs 0.985 before (job 365387).

Figures: `python src/figures.py notes/results_2026-11-08.csv figures/`.
