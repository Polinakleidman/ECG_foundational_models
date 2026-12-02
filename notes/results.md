# Results log

Metric: test macro-AUROC, aggregated over 2.5 s windows (paper's "agg"), single seed (0) unless stated. Paper = Table 4 (finetuning) of Al-Masud et al. 2025/ICLR 2026. Snapshot CSV: `notes/results_2026-12-02.csv` (521 runs; the last complete one is `results_2026-11-18.csv`, 482 runs; produced by `src/collect.py` on the home copy; earlier snapshots `results_2026-11-04.csv` and `results_2026-11-08.csv` are kept).

## Reproduction (in-distribution, finetuning_linear)

![Reproduction vs paper](../figures/reproduction_ptbxl.png)

| Model | PTB-XL all (71) paper / ours | PTB-XL super (5) paper / ours | Notes |
|---|---|---|---|
| ECG-CPC | 0.949 / 0.948 (0.947, 0.949, 0.947) | 0.934 / 0.9328 | 3 runs on "all"; jobs 365401, 365385 (2026-11-03) |
| S4 | 0.941 / 0.942 (0.943, 0.940, 0.942) | 0.932 / 0.9324 | 3 runs on "all" |
| ECGFounder | 0.934 / 0.935 (0.934, 0.936, 0.934) | 0.935 / 0.9355 | 3 runs on "all" |
| ECG-JEPA | 0.940 / 0.938 (0.934, 0.941, 0.939) | 0.921 / 0.9254 | 3 runs on "all"; run 0 was 0.006 below the paper, the mean is 0.002 below |
| Net-1D | 0.929 / 0.926 (0.930, 0.924, 0.925) | 0.924 / 0.9237 | 3 runs on "all"; run 0 diverged at epoch 60, best ckpt = epoch 9 |

Summary (2026-11-04): 10 of 10 cells within ±0.006 of the paper. Ordering on PTB-XL-all is ECG-CPC > S4 > ECGFounder ≈ ECG-JEPA > Net-1D, exactly as in the paper: the only FM that beats the from-scratch S4 is the small SSM-based ECG-CPC, by 0.005. ECG-FM not run (environment deferred).

Repetitions (2026-11-13, three independent runs per model on PTB-XL-all): run-to-run std ≤ 0.003; the means move no cell by more than 0.004 and leave the ordering ECG-CPC > S4 > ECG-JEPA ≈ ECGFounder > Net-1D (paper: ECG-CPC > S4 > ECG-JEPA > ECGFounder > Net-1D) unchanged. ECG-JEPA's first run was its lowest; its mean (0.938) is within 0.002 of the paper.

## Unseen task: Chongqing ACS (6 labels, patient-level split, finetuning_linear, test n=946)

![Chongqing ACS per label](../figures/acs_chongqing.png)

Means over independent repetitions (three runs for ECG-CPC, S4, ECGFounder and Net-1D; two for ECG-JEPA). Individual macro-AUROC values in brackets.

| Model | macro-AUROC (runs) | AUPRC | STEMI | NSTEMI | UA | OMI | AMI | CTO |
|---|---|---|---|---|---|---|---|---|
| ECG-CPC | 0.832 (0.833, 0.836, 0.828) | 0.587 | 0.933 | 0.808 | 0.767 | 0.868 | 0.892 | 0.724 |
| ECG-JEPA | 0.825 (0.825, 0.824) | 0.586 | 0.923 | 0.778 | 0.797 | 0.871 | 0.877 | 0.700 |
| S4 | 0.823 (0.820, 0.821, 0.826) | 0.575 | 0.927 | 0.804 | 0.783 | 0.861 | 0.883 | 0.678 |
| ECGFounder | 0.813 (0.814, 0.812, 0.814) | 0.554 | 0.925 | 0.757 | 0.767 | 0.853 | 0.865 | 0.712 |
| Net-1D | 0.808 (0.808, 0.805, 0.811) | 0.552 | 0.911 | 0.777 | 0.809 | 0.844 | 0.867 | 0.640 |

Run-to-run spread on the macro-AUROC is ≤ 0.008 (range) for every model, so the ranking ECG-CPC > ECG-JEPA ≈ S4 > ECGFounder > Net-1D is stable; the gaps between neighbours (0.002–0.010) are nevertheless smaller than the ±0.02 bootstrap CI of a single run (see the calibration section). (An earlier S4 run whose checkpoint was lost on a dead OST scored 0.827, i.e. seed spread for S4 can reach 0.007.) STEMI is easy for every model, CTO (chronic total occlusion) is close to unreadable from the ECG. Same picture as the paper's "reality check": FMs do not separate from S4 on a task none of them saw in pretraining.

## Cross-domain transfer (harm6: 1AVB, RBBB, LBBB, SBRAD, AFIB, STACH; trained on PTB-XL, eval-only elsewhere)

![Cross-domain transfer](../figures/xdomain_harm6.png)

Mean over three independent repetitions per cell (individual runs in brackets, run 0 first; complete 2026-11-12). Run-to-run std is ≤ 0.007 everywhere except the cells marked in the reading below.

| Model | PTB-XL (in-dist) | CODE-15% (Brazil, n=1361) | SPH (China) | Chapman (China) | CPSC2018 (China) | CPSC-Extra (China) | Georgia (USA) | Ningbo (China, 5 labels, n=2460) |
|---|---|---|---|---|---|---|---|---|
| ECG-CPC | 0.987 (0.987, 0.987, 0.987) | 0.883 (0.885, 0.889, 0.875) | 0.992 (0.993, 0.992, 0.992) | 0.983 (0.982, 0.986, 0.981) | 0.940 (0.940, 0.944, 0.936) | 0.885 (0.884, 0.888, 0.882) | 0.968 (0.968, 0.969, 0.967) | 0.968 (0.969, 0.969, 0.966) |
| ECGFounder | 0.986 (0.986, 0.986, 0.986) | 0.916 (0.913, 0.916, 0.918) | 0.994 (0.994, 0.994, 0.993) | 0.980 (0.984, 0.977, 0.979) | 0.951 (0.948, 0.948, 0.955) | 0.894 (0.884, 0.887, 0.910) | 0.977 (0.976, 0.976, 0.979) | 0.986 (0.986, 0.987, 0.986) |
| ECG-JEPA | 0.986 (0.985, 0.986, 0.986) | 0.982 * (0.977, 0.985, 0.983) | 0.993 (0.994, 0.993, 0.992) | 0.980 * (0.978, 0.986, 0.976) | 0.954 (0.961, 0.948, 0.954) | 0.890 (0.910, 0.896, 0.863) | 0.975 (0.974, 0.975, 0.975) | 0.980 * (0.980, 0.983, 0.978) |
| S4 | 0.986 (0.986, 0.986, 0.985) | 0.829 (0.849, 0.768, 0.870) | 0.993 (0.993, 0.993, 0.994) | 0.980 (0.979, 0.981, 0.980) | 0.942 (0.944, 0.939, 0.944) | 0.865 (0.872, 0.849, 0.873) | 0.970 (0.971, 0.969, 0.971) | 0.979 (0.979, 0.978, 0.981) |
| Net-1D | 0.982 (0.982, 0.984, 0.982) | 0.699 (0.729, 0.681, 0.689) | 0.993 (0.993, 0.994, 0.994) | 0.978 (0.972, 0.983, 0.980) | 0.946 (0.948, 0.945, 0.944) | 0.887 (0.889, 0.884, 0.886) | 0.967 (0.966, 0.972, 0.964) | 0.984 (0.978, 0.986, 0.987) |
| *seen in pretraining by* | – | ECG-JEPA | – | ECG-JEPA | – | – | – | ECG-JEPA |

\* ECG-JEPA (Kim et al. 2024 checkpoint) was pretrained on Chapman, Ningbo and CODE-15%, so these three targets are not unseen for it. ECGFounder (HEEDB, USA) and ECG-CPC (MIMIC-IV-ECG, USA) are clean for every target. Ningbo has no atrial-fibrillation label (its "AF" code is atrial flutter), so AFIB AUROC is undefined there; the upstream metric silently substitutes 0.5 for it (S4 job 368150 prints macro 0.899), whereas `src/analysis.macro_auroc` averages the 5 defined labels (S4: 1AVB 0.967, RBBB 0.992, LBBB 0.999, SBRAD 0.946, STACH 0.992 → 0.979). The table reports the 5-label mean (jobs 368150–368153, 369006). The only label with spread on Ningbo is SBRAD: ECGFounder 0.968, S4 0.946, ECG-JEPA 0.936, Net-1D 0.934, ECG-CPC 0.901; the other four are ≥0.965 for every model. Earlier Ningbo evals were NaN because the harm6 map used CinC long names instead of Ningbo's Chapman-style abbreviations (fixed 2026-11-04, all 5 models re-evaluated).

Reading (final, three repetitions per cell, 2026-11-12): the foundation models are stable under shift and the from-scratch models are not. On CODE-15% the run-to-run range is ≤ 0.014 for ECG-CPC (0.875–0.889), ECGFounder (0.913–0.918) and ECG-JEPA (0.983–0.985), but 0.102 for S4 (0.768–0.870, std 0.054) and 0.048 for Net-1D (0.681–0.729), although all three runs of every model are identical in distribution (PTB-XL ±0.002). The ordering ECGFounder > ECG-CPC > S4 > Net-1D holds in every single repetition. A single S4 run can therefore land anywhere between "close to the FMs" and "0.15 below", which is why single-seed cross-domain numbers (ours on 11-10 and, as far as one can tell, the paper's) should not be read to the third digit for from-scratch models. CPSC-Extra is the second noisy target, and there the FMs are noisy too (ECGFounder 0.884–0.910, ECG-JEPA 0.863–0.910): the FM-over-S4 margin on CPSC-Extra (0.865 vs 0.885–0.894) is inside the repetition noise, unlike on CODE-15% where it is 0.05–0.09 with non-overlapping ranges. Robustness to shift, not mean accuracy, is the property pretraining buys here.

- Within-China and USA targets are easy for everyone (0.94–0.99); the between-model spread is ≤0.02, i.e. FM pretraining buys nothing there. Ningbo confirms it: 0.969–0.986, with ECG-CPC last.
- CODE-15% is the one target with a real shift (3× larger amplitude, baseline offset, 400 Hz): spread 0.73–0.91 among the clean models, ordered ECGFounder > ECG-CPC > S4 > Net-1D. This is the first place where pretraining visibly helps, and it helps the two models pretrained on the largest corpora the most.
- CPSC-Extra is the hardest in-China target (0.87–0.91); its label distribution is the most different from PTB-XL's.
- Planned checks: z-normalisation ablation for CODE-15%, evaluation on all 132k CODE-15% harm6 records instead of 1361, "seen in pretraining" column.

harm6 in-distribution on PTB-XL (finetuning_linear): ECG-CPC 0.987, ECGFounder 0.986, S4 0.986, ECG-JEPA 0.985, Net-1D 0.982.

Protocol audit (2026-11-13): the queue runner used to treat an eval line as ready as soon as the source run had a `best_model.ckpt`, which Lightning writes during training. A file-time audit of all 300+ eval-only runs (`audit_evals.py`: eval start vs last checkpoint write) found that every eval used the checkpoint the training finally kept, except the ECG-JEPA seed-0 evals on CODE-15% and SPH, which were produced from the first (2026-10-29) training of that configuration before it was re-run on 2026-11-03 after a node failure. Those two cells were re-evaluated with the current checkpoint on 2026-11-14 (CODE-15% 0.977 instead of 0.984, SPH 0.994 instead of 0.990; the three-run means move by −0.002 and +0.001), and the runner now requires the exported test predictions of the source run.

## Reverse transfer: trained on CODE-15% (Brazil), evaluated everywhere (harm6, finetuning_linear, one run per cell)

![Reverse transfer](../figures/xdomain_reverse.png)

Training on CODE-15% uses 10 of its 98 folds (34.5k records, 50 epochs; 338k × 100 epochs does not fit the 12 h job limit) and the same test fold as the cross-domain evaluation above (n = 1361, ≥ 10 s records), so the in-distribution column is directly comparable with the CODE-15% column of the previous table.

| Model | CODE-15% (in-dist) | PTB-XL (Germany) | SPH | Chapman | CPSC2018 | CPSC-Extra | Georgia (USA) | Ningbo (5 labels) |
|---|---|---|---|---|---|---|---|---|
| ECG-CPC | 0.979 | 0.974 | 0.988 | 0.964 | 0.946 | 0.871 | 0.966 | 0.951 |
| ECGFounder | 0.982 | 0.977 | 0.993 | 0.962 | 0.947 | 0.895 | 0.972 | 0.955 |
| ECG-JEPA | 0.984 * | 0.968 | 0.982 | 0.912 * | 0.952 | 0.885 | 0.947 | 0.900 * |
| S4 | 0.984 | 0.951 | 0.970 | 0.903 | 0.896 | 0.808 | 0.924 | 0.894 |
| Net-1D | 0.966 | 0.968 | 0.986 | 0.951 | 0.913 | 0.843 | 0.957 | 0.959 |

\* seen in pretraining by ECG-JEPA. Paper Table 4 CODE-15% (full data, 100 epochs): 0.983–0.991; our 10-fold/50-epoch runs reach 0.966–0.984 with the same six labels.

- The shift is asymmetric. PTB-XL → CODE-15% costs 0.07 (ECGFounder) to 0.28 (Net-1D); CODE-15% → PTB-XL costs only 0.01–0.03 (ECGFounder 0.977, ECG-CPC 0.974, ECG-JEPA and Net-1D 0.968, S4 0.951). A model trained on the noisier, larger, 400 Hz Brazilian data transfers to the clean German data almost for free, not the reverse.
- S4, the best model in distribution (0.984, tied with ECG-JEPA), is the worst transferer in this direction on every target (Chapman 0.903, Ningbo 0.894, CPSC-Extra 0.808, CPSC2018 0.896). ECG-JEPA also drops on Chapman (0.912) and Ningbo (0.900) even though both were in its pretraining corpus. Net-1D transfers *better* than S4 from CODE-15% while being much worse from PTB-XL: the from-scratch models' out-of-domain behaviour depends on the source, the FMs' does not.
- ECGFounder and ECG-CPC are the most robust in both directions (worst cell 0.871/0.895 on CPSC-Extra, otherwise ≥ 0.946). Same conclusion as above, from the other side: pretraining buys robustness, not peak accuracy.
- One run per cell (repetitions not planned, GPU budget); differences below ~0.02 should not be interpreted.

## Training source: PTB-XL vs CODE-15% vs SPH vs Chapman (harm6, finetuning_linear, 2026-11-18)

![Source matrix](../figures/source_matrix.png)

Same six labels, same eight test folds; rows = training source, columns = evaluation target. PTB-XL and CODE-15% rows are means over the existing repetitions (3 and 1), SPH and Chapman rows are one run per cell (SPH: 100 epochs on the SPH training folds; Chapman likewise). Macro-AUROC, test-time aggregation.

| Source → target | S4 | Net-1D | ECG-CPC | ECGFounder | ECG-JEPA |
|---|---|---|---|---|---|
| SPH → PTB-XL | 0.976 | 0.974 | 0.976 | 0.982 | 0.974 |
| SPH → CODE-15% | **0.626** | **0.656** | **0.724** | 0.944 | 0.964 |
| SPH → Chapman | 0.981 | 0.981 | 0.980 | 0.976 | 0.974 |
| SPH → CPSC2018 | 0.961 | 0.974 | 0.963 | 0.967 | 0.951 |
| SPH → CPSC-Extra | 0.839 | 0.882 | 0.857 | 0.909 | 0.845 |
| SPH → Georgia | 0.970 | 0.972 | 0.972 | 0.978 | 0.974 |
| SPH → Ningbo | 0.987 | 0.985 | 0.988 | 0.990 | 0.987 |
| Chapman → PTB-XL | 0.979 | 0.975 | 0.980 | 0.977 | 0.981 |
| Chapman → CODE-15% | **0.802** | **0.789** | 0.867 | 0.931 | 0.975 |
| Chapman → SPH | 0.993 | 0.992 | 0.993 | 0.993 | 0.993 |
| Chapman → CPSC2018 | 0.961 | 0.966 | 0.961 | 0.972 | 0.964 |
| Chapman → CPSC-Extra | 0.847 | 0.902 | 0.867 | 0.896 | 0.859 |
| Chapman → Georgia | 0.972 | 0.974 | 0.969 | 0.978 | 0.976 |
| Chapman → Ningbo | 0.990 | 0.992 | 0.992 | 0.994 | 0.992 |
| mean off-domain, source PTB-XL | 0.937 | 0.922 | 0.946 | 0.957 | 0.965 |
| mean off-domain, source CODE-15% | 0.907 | 0.940 | 0.952 | 0.957 | 0.935 |
| mean off-domain, source SPH | 0.906 | 0.918 | 0.923 | 0.964 | 0.953 |
| mean off-domain, source Chapman | 0.935 | 0.941 | 0.947 | 0.963 | 0.963 |

In distribution the new sources are the easiest datasets of the benchmark: SPH 0.995–0.996 for every model, Chapman 0.984–0.995.

- CODE-15% is the only hard target, whatever the source. Every other target stays at ≥ 0.94 from every source except CPSC-Extra (0.84–0.91, 344 test records). From SPH the Brazilian data costs the from-scratch models more than from PTB-XL: S4 0.626 (0.829 from PTB-XL), Net-1D 0.656 (0.699), ECG-CPC 0.724 (0.883). From Chapman: 0.80 / 0.79 / 0.87. Net-1D trained on SPH is also badly calibrated on CODE-15% (macro ECE 0.43).
- The pretrained encoders are source-invariant, the others are not. ECGFounder's mean off-domain AUROC is 0.957–0.964 whichever of the four sources it is fine-tuned on, ECG-JEPA 0.935–0.965; S4 moves 0.906–0.937 and ECG-CPC 0.923–0.952. On CODE-15% specifically, ECGFounder keeps 0.92–0.94 and ECG-JEPA 0.96–0.98 from any source, whereas S4/Net-1D/ECG-CPC lose 0.1–0.3 depending on where they were trained. This is the same ordering as the PTB-XL → CODE-15% result, now shown to hold for three different sources: the robustness is a property of the pretrained encoder, not of a lucky PTB-XL fit.
- "Easy" source ≠ good source. SPH is the dataset every model solves to 0.996 in distribution and it is the worst source for the from-scratch models (mean off-domain 0.906–0.923 vs 0.937–0.946 from PTB-XL). Chapman, with the same labels, is as good a source as PTB-XL for every model. A clean in-distribution score says nothing about what the fine-tuned model has learned.
- Country effect on the Chinese targets: from SPH or Chapman, CPSC2018 (0.95–0.97) and Ningbo (0.985–0.994) are 0.01–0.02 above the PTB-XL-sourced numbers for every model, and CPSC-Extra is unchanged. Small, consistent, and the opposite direction of the CODE-15% drop.
- Sex gap under the new sources (female − male, CODE-15% target, `notes/analysis_2026-11-18.csv`): Chapman-sourced Net-1D +0.09, ECGFounder +0.04, ECG-JEPA +0.03, ECG-CPC +0.02, S4 +0.02; SPH-sourced ECG-CPC −0.09, S4 −0.04, Net-1D 0.00, ECGFounder +0.03, ECG-JEPA +0.03. The gap changes sign with the source for the from-scratch models, so it is not a fixed property of the CODE-15% test set either; the foundation models keep a small positive gap from every source.
- One run per SPH/Chapman cell; the PTB-XL → CODE-15% repetitions moved ≤ 0.03 (ECG-CPC) to 0.08 (S4), so only differences ≥ 0.05 in the CODE-15% column should be read. The qualitative picture (FMs ≥ 0.92, from-scratch ≤ 0.87 on CODE-15% from any non-Brazilian source) is far outside that.

## What the CODE-15% shift is made of: device signature, CODE-test, input alignment (2026-12-02, seed 0; repeats queued)

Three checks of the one result that carried the cross-domain story so far (PTB-XL → CODE-15%: from-scratch models 0.70–0.83, ECG-CPC 0.88, ECGFounder 0.92, ECG-JEPA 0.98). Snapshot `notes/results_2026-12-02.csv` (521 runs).

### 1. Signal statistics per dataset

`src/signal_stats.py`: up to 1500 records of each test fold, medians over records, amplitudes in mV exactly as the upstream preprocessing stores them and as the models receive them (`--normalize False`). Baseline offset = |mean| per lead, averaged over leads; QRS peak-to-peak = 0.5–99.5 percentile range of lead II after a 0.5 Hz high-pass. Full table: `outputs/signal_stats_2026-12-02.csv`.

| Dataset | n | Length (s) | Baseline offset (mV) | Std, raw | Std, high-passed | QRS peak-to-peak, lead II (mV) | Power above 40 Hz |
|---|---|---|---|---|---|---|---|
| PTB-XL (Germany) | 1500 | 10.0 | 0.003 | 0.174 | 0.157 | 0.88 | 1.10 % |
| CODE-15% (10 s) (Brazil, TNMG) | 1361 | 10.2 | **0.991** | 0.474 | 0.295 | **1.74** | 0.06 % |
| CODE-15% (7 s) (Brazil, TNMG) | 1500 | 7.3 | **0.005** | 0.313 | 0.307 | **1.87** | 0.47 % |
| CODE-test (Brazil, TNMG) | 827 | 7.3 | **0.005** | 0.314 | 0.284 | **1.73** | 0.33 % |
| SaMi-Trop (Brazil, TNMG) | 1500 | 10.2 | **0.521** | 0.370 | 0.253 | **1.51** | 0.40 % |
| SPH (China) | 1500 | 10.0 | 0.001 | 0.152 | 0.154 | 0.89 | 0.54 % |
| Chapman (China) | 1064 | 10.0 | 0.007 | 0.189 | 0.179 | 0.96 | 2.18 % |
| Georgia (USA) | 1042 | 10.0 | 0.007 | 0.159 | 0.149 | 0.92 | 1.31 % |
| CPSC2018 (China) | 686 | 12.0 | 0.000 | 0.176 | 0.175 | 0.91 | 0.84 % |
| CPSC-Extra (China) | 346 | 12.0 | 0.000 | 0.174 | 0.171 | 0.84 | 0.75 % |
| Ningbo (China) | 1500 | 10.0 | 0.006 | 0.177 | 0.169 | 0.96 | 2.16 % |
| Chongqing (China) | 946 | 10.0 | 0.000 | 0.159 | 0.159 | 0.81 | 0.06 % |

- Nine datasets from Germany, China and the USA, recorded on different devices, agree with each other: QRS amplitude 0.81–0.96 mV in lead II, baseline offset ≤ 0.007 mV. Country and device are not visible at this level.
- Every dataset from the Brazilian TNMG network has **about twice the amplitude** (1.5–1.9 mV). A population does not have twice the QRS voltage; this is a gain convention of the export.
- The 10 s CODE-15% records additionally carry a **DC offset of about 1 mV** (99.2 % of all 131,954 ten-second records exceed 0.5 mV in at least one lead; 9.2 % of the 213,155 seven-second records do) and are low-passed (0.06 % of the power above 40 Hz, against 0.3–2 % in the other datasets; only Chongqing is filtered as hard). SaMi-Trop sits in between on the offset (0.52 mV).
- The upstream protocol keeps only records ≥ 4000 samples, so the benchmark's CODE-15% test fold (n = 1361) consists entirely of the offset-carrying 10 s records. The earlier all-lengths ablation (Net-1D 0.896 on all records vs 0.699 on the 10 s fold) was this effect.
- Link to the Chagas shortcuts: the per-lead offset alone separates 10 s from 7 s CODE-15% records with AUROC 0.96, predicts the self-reported Chagas label with 0.69 (record length itself: 0.67) and separates SaMi-Trop from 10 s CODE-15% negatives with 0.71. The "recording format" the Chagas models latched onto is, to a large part, this offset; it does not explain the whole cohort shortcut (logistic regression on the 24 per-lead mean/std features: 0.67 on the test fold).

### 2. CODE-test: the same network with cardiologist labels

CODE-test (Ribeiro et al. 2020): 827 TNMG tracings annotated by consensus of cardiologists, the six harm6 labels, evaluation only (`harm6_code_testall`; positives 1AVB 28, RBBB 34, LBBB 30, SBRAD 16, AFIB 13, STACH 37). One record has 2.05 s of signal and is dropped by the 2.5 s crop (n = 826). 537 records are 7 s and 287 are 10 s; double amplitude like all TNMG data, but no DC offset (0.005 mV). Macro-AUROC, one run per cell.

| Source → target | S4 | Net-1D | ECG-CPC | ECGFounder | ECG-JEPA† |
|---|---|---|---|---|---|
| PTB-XL → CODE-test | 0.935 | 0.934 | 0.949 | 0.978 | 0.998 |
| SPH → CODE-test | 0.908 | 0.918 | 0.928 | 0.990 | 0.997 |
| Chapman → CODE-test | 0.925 | 0.914 | 0.958 | 0.981 | 0.995 |
| CODE-15% → CODE-test | 0.982 | 0.991 | 0.994 | 0.994 | 0.997 |
| *PTB-XL → CODE-15% 10 s fold (3 seeds)* | *0.829* | *0.699* | *0.883* | *0.916* | *0.982* |
| *SPH → CODE-15% 10 s fold* | *0.626* | *0.656* | *0.724* | *0.944* | *0.964* |
| *Chapman → CODE-15% 10 s fold* | *0.802* | *0.789* | *0.867* | *0.931* | *0.975* |
| *CODE-15% → CODE-15% 10 s fold (in distribution)* | *0.984* | *0.966* | *0.979* | *0.982* | *0.984* |

† ECG-JEPA takes 10 s input, so it is scored on the 287 ten-second records only; CODE-15% was part of its pretraining data.

- Label noise is not what limits the Brazilian numbers. Models trained on the routine CODE-15% labels (taken from the clinical reports) reach 0.98–0.997 against the cardiologist consensus.
- From the three non-Brazilian sources the from-scratch models and ECG-CPC score 0.91–0.96 on CODE-test, against 0.63–0.88 on the CODE-15% 10 s fold from the same sources. Same hospital network, same population, same label definitions: the difference between the two targets is the recording format (and the label source, which the next table rules out).
- A gap of 0.04–0.08 to the in-network models remains for S4, Net-1D and ECG-CPC on CODE-test; ECGFounder and ECG-JEPA have none. CODE-test still has the doubled amplitude. With ×0.5 (PTB-XL source): S4 0.935 → 0.948, Net-1D 0.934 → 0.969, ECG-CPC 0.949 → 0.957, ECGFounder 0.978 → 0.991, ECG-JEPA 0.998 → 0.998. The gain explains the whole gap for ECGFounder and most of it for Net-1D; S4 and ECG-CPC keep 0.03–0.04 that the two constants do not explain (CODE-test is mostly the older 7 s format, which the alignment was not tuned for).
- 13–37 positives per label: differences below about 0.02 are not interpretable; confidence intervals come with the bootstrap run.

### 3. Input alignment at evaluation time (no retraining)

![Input alignment](../figures/input_alignment.png)

`src/input_tfm.py`, switched on by an `@<spec>` suffix of the evaluation dataset (`eval_bench.sh` → `INPUT_TFM`): the stored weights are evaluated unchanged, only the test records are transformed before cropping. `×0.5` multiplies by the gain factor read off table 1; `center` subtracts each lead's mean over the record. PTB-XL-trained models, CODE-15% 10 s fold (n = 1361), seed 0.

| PTB-XL → CODE-15% (10 s fold) | S4 | Net-1D | ECG-CPC | ECGFounder | ECG-JEPA |
|---|---|---|---|---|---|
| raw input (benchmark protocol) | 0.849 | 0.729 | 0.885 | 0.913 | 0.977 |
| ×0.5 | 0.883 | 0.829 | 0.905 | 0.967 | 0.975 |
| center + ×0.5 | **0.980** | **0.967** | **0.968** | **0.981** | 0.975 |
| *trained on CODE-15% (in distribution)* | *0.984* | *0.966* | *0.979* | *0.982* | *0.984* |
| SPH-trained, raw input | 0.626 | 0.656 | 0.724 | 0.944 | 0.964 |
| SPH-trained, center + ×0.5 | **0.973** | **0.973** | **0.979** | **0.982** | 0.969 |
| macro-AUPRC (PTB-XL-trained), raw → center + ×0.5 | 0.258 → 0.603 | 0.127 → 0.613 | 0.341 → 0.630 | 0.185 → 0.618 | 0.631 → 0.595 |

- Two constants, subtract the DC level and halve the amplitude, bring every PTB-XL-trained model to the level of a model trained on CODE-15% itself (0.967–0.981 vs 0.966–0.984). The PTB-XL → CODE-15% "distribution shift" of the benchmark protocol is an input-format mismatch. It is not Brazil vs Germany, not label noise (the test labels are the same noisy ones in every row) and not the sampling rate.
- It holds for the worst cell of the source matrix as well: SPH-trained S4 goes from 0.626 to 0.973 and all five SPH-trained models end at 0.969–0.982. "SPH is a bad source" was the same artefact.
- The ranking under shift was a ranking of tolerance to offset and gain. ECG-JEPA is invariant to both (0.977 / 0.975 / 0.975). ECGFounder needs only the gain (0.913 → 0.967). ECG-CPC and the from-scratch models need the centring: on top of the gain it adds 0.06 (ECG-CPC), 0.10 (S4) and 0.14 (Net-1D). After alignment S4, trained from scratch on 17k PTB-XL records, equals ECGFounder (0.980 vs 0.981), and the five models span 0.014; macro-AUPRC equalises at 0.60–0.63.
- What this does to the earlier sections. "CODE-15% is the only hard target from any source", "the pretrained encoders are source-invariant", the ECE jump of ECGFounder, the sex gap and the label-efficiency curves under shift were all measured on raw inputs, i.e. on the format mismatch. They stay valid as statements about robustness to a mis-specified input scale and offset, which is a real deployment property (a different export from the same kind of device). They are not evidence that pretraining generalises better across populations: on the open data used here no population shift of that size exists once the inputs are aligned.
- Still queued: seeds 1–2; the statistics-matching variants (`match`, `zs`, `center` and `gain` alone); controls where alignment must change nothing (PTB-XL and Georgia test folds); Chapman as source; CODE-15% all lengths.

## Unseen task: Chagas disease (trained on CODE-15% self-reported label; SaMi-Trop sensitivity, PTB-XL specificity)

Training on the same 10 CODE-15% folds (34.3k training records, 620 self-reported Chagas positives), 50 epochs, all record lengths kept. Evaluation (`src/chagas_eval.py`, `outputs/chagas_<model>_s0.json`): CODE-15% test fold (n = 3423, 54 positives, 200-resample bootstrap CI), SaMi-Trop (1631 serologically confirmed positives → sensitivity), PTB-XL test fold (2198 assumed negatives → specificity), and the pooled SaMi-Trop + PTB-XL AUROC, the Challenge-2025 style "strong-label" evaluation. Operating point: the threshold that gives 90 % specificity on PTB-XL.

| Model | CODE-15% AUROC (95 % CI) | AUPRC | sens. SaMi-Trop @ spec 0.90 PTB-XL | sens. CODE-15% @ same thr. | pooled SaMi-Trop vs PTB-XL AUROC |
|---|---|---|---|---|---|
| ECGFounder | 0.885 (0.847–0.916) | 0.199 | 0.158 | 0.389 | 0.376 |
| S4 | 0.880 (0.839–0.912) | 0.141 | 0.097 | 0.259 | 0.265 |
| ECG-CPC | 0.878 (0.838–0.909) | 0.215 | 0.162 | 0.426 | 0.333 |
| Net-1D | 0.855 (0.809–0.889) | 0.165 | 0.143 | 0.222 | 0.346 |
| ECG-JEPA | not evaluable (10 s input window drops the 7 s traces: 1351 test records, 1 positive) | – | – | – | – |

Reading: in distribution the four evaluable models are within one CI of each other (0.855–0.885), and the task looks learnable. It is not what it looks like. On confirmed positives every model is close to useless: 10–16 % sensitivity at 90 % specificity on PTB-XL, and the pooled AUROC is *below 0.5* for all four (0.27–0.38), i.e. German controls receive higher Chagas scores than Brazilian serologically confirmed cases. SaMi-Trop scores sit at the level of CODE-15% negatives (median 0.002 vs 0.001 for ECG-CPC).

Error analysis (2026-11-12, `notes/plan.md`): the self-reported label is confounded with the recording format. In the CODE-15% training folds the positive rate is 2.84 % among 7 s records (2934 samples, n = 20.9k) and 0.20 % among 10 s records (4096 samples, n = 13.4k); in the test fold 53 of 54 positives are 7 s traces. The models learn that signature: *among negatives only*, the Chagas score separates 7 s from 10 s records with AUROC 0.92 (ECG-CPC, ECGFounder, Net-1D) to 0.96 (S4). Restricted to 7 s records the in-distribution AUROC drops to 0.78–0.83. SaMi-Trop records are all 10 s (4096 samples), so they fall on the "negative" side of the shortcut regardless of disease. The record length itself is never seen by the models (2.5 s crops), so the cue must be a device/era characteristic of the signal that co-varies with the trace length in the TNMG network; SaMi-Trop preprocessing was checked against CODE-15% (per-lead std 0.23–0.43 vs 0.20–0.47, means ≈ 0, same 400 Hz pipeline) and is not the cause. Pretraining does not protect against this shortcut: ECGFounder, ECG-CPC and the from-scratch models fail identically. This is the clearest "reality check" result of the project: an unseen task where in-distribution AUROC, CIs and calibration (ECE 0.003–0.013) all look fine and the model has learned the acquisition protocol instead of the disease. **Follow-up: training on 7 s records only** (`chagas_code15_7s`: the 10 s records are removed from the training folds, 20,909 training records, 593 positives; validation and test folds unchanged; 50 epochs, one run; `outputs/chagas_<model>_s0__7s.json`). This removes the label–format imbalance from the training signal entirely. It does not restore transfer:

| Model (7 s-only training) | CODE-15% test AUROC (all lengths) | within 7 s records | AUROC "is 7 s" among negatives | sens. SaMi-Trop @ spec 0.90 PTB-XL | pooled SaMi-Trop vs PTB-XL AUROC |
|---|---|---|---|---|---|
| ECGFounder | 0.873 (0.885) | 0.829 (0.829) | 0.81 (0.92) | 0.185 (0.158) | 0.456 (0.376) |
| S4 | 0.881 (0.880) | 0.829 (0.829) | 0.94 (0.96) | 0.118 (0.097) | 0.262 (0.265) |
| ECG-CPC | 0.877 (0.878) | 0.811 (0.811) | 0.95 (0.92) | 0.135 (0.162) | 0.275 (0.333) |
| Net-1D | 0.836 (0.855) | 0.784 (0.784) | 0.81 (0.92) | 0.175 (0.143) | 0.399 (0.346) |

(All-lengths training in brackets.) Within the 7 s records the AUROC is identical to the all-lengths models (0.78–0.83), i.e. the weak label carries only that much learnable signal per format. The models that never saw a 10 s record still score 10 s negatives far below 7 s negatives (format AUROC 0.81–0.95): the 10 s TNMG recordings are simply off the training manifold and get low scores, so the format cue is not something the models were *taught* by the imbalance, it is in the signal. On confirmed positives nothing changes materially (sensitivity 12–19 % at 90 % PTB-XL specificity, pooled AUROC 0.26–0.46, still below 0.5 for every model). Conclusion for the report: a Chagas detector trained on CODE-15% self-reported labels alone does not transfer to serologically confirmed cases recorded in the other acquisition format, with or without the format imbalance, and no pretrained encoder changes that. The Challenge-2025 approach of mixing SaMi-Trop into training is the practical remedy, but it removes the only confirmed-positive test set. A length-balanced *evaluation* would need confirmed positives in the 7 s format, which no public set offers.

### Chagas with confirmed labels (`chagas_strong`, 2026-11-17)

Second follow-up: SaMi-Trop (1631 serologically confirmed positives, all 10 s TNMG records) against the 13,271 10 s CODE-15% records whose self-reported label is 0, same acquisition format on both sides, patient-level 10 folds (test fold 1513 records, 163 positives), 100 epochs, one run (`src/chagas_strong_eval.py`, `outputs/chagas_strong_2026-11-17.csv`). Threshold = 90 % specificity on the in-distribution negatives.

| Model | AUROC [95 % CI] | AUPRC | AUROC <40 / 40–60 / 60–80 | sens. @ spec 0.90 | spec. on PTB-XL | spec. on all CODE-15% negatives (7 s + 10 s) | AUROC "is 7 s" among CODE-15% negatives |
|---|---|---|---|---|---|---|---|
| ECG-JEPA | 0.950 [0.927, 0.968] | 0.846 | 0.937 / 0.948 / 0.935 | 0.877 | (eval queued) | – (10 s only) | – |
| S4 | 0.942 [0.920, 0.960] | 0.803 | 0.944 / 0.940 / 0.932 | 0.859 | **0.019** | 0.388 | 0.972 |
| ECG-CPC | 0.937 [0.910, 0.958] | 0.817 | 0.977 / 0.922 / 0.932 | 0.840 | **0.170** | 0.389 | 0.973 |
| Net-1D | 0.929 [0.901, 0.952] | 0.793 | 0.979 / 0.921 / 0.908 | 0.804 | **0.008** | 0.413 | 0.951 |
| ECGFounder | 0.922 [0.898, 0.942] | 0.752 | 0.941 / 0.913 / 0.914 | 0.791 | **0.343** | (eval queued) | – |

Reading: with confirmed labels the task looks solved in distribution (AUROC 0.92–0.95, sensitivity 79–88 % at 90 % specificity), the AUROC is the same in every age bin and in both sexes (SaMi-Trop patients are older, median 61 vs 54, and more often women, 66 % vs 57 %, so age/sex are not what is being read), and the five models are within one CI of each other. The specificity column says what was learned: on PTB-XL, 2198 German records with no Chagas, the models call 66–99 % of the records positive at the threshold that gives 90 % specificity on CODE-15%, and on the 7 s CODE-15% records (same hospital network, older acquisition format, self-reported negative) specificity drops to 0.39 while the score separates 7 s from 10 s negatives with AUROC 0.95–0.97. The classifier is a *CODE-15%-10 s-negative detector*: anything that is not a 10 s CODE-15% recording, a different device (PTB-XL) or a different TNMG format (7 s), falls on the positive side. SaMi-Trop and CODE-15% come from the same telehealth network but are separate campaigns, so a cohort/acquisition signature is available and is easier than the disease. ECGFounder keeps the most specificity on PTB-XL (0.34 vs 0.01–0.17), i.e. the supervised-pretrained encoder is the least willing to read acquisition style as disease, but no model is usable. Together with the weak-label result this closes the Chagas question for this project: on the public data every training design has a shortcut (recording format with self-reported labels, cohort with confirmed labels), the in-distribution metrics are blind to it, and pretraining changes the size of the problem, not its existence. Exactly the Challenge-2025 training mix (SaMi-Trop positives + CODE-15% negatives) is affected.

## Label efficiency under shift (harm6, trained on 1 / 5 / 10 / 25 % of the PTB-XL training labels, 100 epochs)

![Label efficiency](../figures/label_efficiency.png)

`--label-ratio N` keeps a random N % of the 17,418 PTB-XL training records (174 / 871 / 1,742 / 4,355; validation and test folds complete; `LABEL_SEED` = 0), everything else as in the full runs. Evaluated in distribution and, without re-training, on CODE-15%, Georgia and SPH. Values at 100 % are the three-run means from the cross-domain table; the 1 % and 5 % cells are means of two repetitions (`LABEL_SEED` 0 and 1 = different subset and initialisation; individual runs listed below the table), 10 % and 25 % are single runs.

| Model | PTB-XL 1 % | 5 % | 10 % | 25 % | 100 % | CODE-15% 1 % | 5 % | 10 % | 25 % | 100 % | Georgia 1 % | 5 % | 10 % | 25 % | 100 % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ECGFounder | 0.948 | 0.978 | 0.979 | 0.985 | 0.986 | 0.830 | 0.888 | 0.888 | 0.911 | 0.916 | 0.926 | 0.966 | 0.967 | 0.974 | 0.977 |
| ECG-JEPA * | 0.964 | 0.981 | 0.979 | 0.983 | 0.986 | 0.967 * | 0.980 * | 0.978 * | 0.981 * | 0.982 * | 0.939 | 0.962 | 0.956 | 0.969 | 0.975 |
| ECG-CPC | 0.827 | 0.980 | 0.982 | 0.985 | 0.987 | 0.556 | 0.752 | 0.800 | 0.880 | 0.883 | 0.729 | 0.958 | 0.960 | 0.969 | 0.968 |
| S4 | 0.827 | 0.957 | 0.973 | 0.981 | 0.986 | 0.578 | 0.608 | 0.666 | 0.767 | 0.829 | 0.770 | 0.924 | 0.943 | 0.961 | 0.970 |
| Net-1D | 0.856 | 0.966 | 0.969 | 0.981 | 0.982 | 0.617 | 0.669 | 0.720 | 0.726 | 0.699 | 0.799 | 0.928 | 0.933 | 0.961 | 0.967 |

\* ECG-JEPA was pretrained on CODE-15%. SPH: every model ≥ 0.985 from 5 % on (ECGFounder 0.964, ECG-JEPA 0.977 vs 0.79–0.87 at 1 %). Individual 1 % runs (seed 0 / seed 1), PTB-XL · CODE-15% · Georgia: ECGFounder 0.951/0.945 · 0.821/0.839 · 0.910/0.941; ECG-CPC 0.811/0.843 · 0.534/0.577 · 0.716/0.742; S4 0.823/0.831 · 0.578/0.577 · 0.741/0.799; Net-1D 0.856/0.855 · 0.637/0.597 · 0.767/0.831; ECG-JEPA 0.961/0.967 · 0.961/0.973 · 0.926/0.952. Individual 5 % runs on CODE-15%: ECGFounder 0.887/0.889, ECG-JEPA 0.982/0.977, ECG-CPC 0.721/0.782, S4 0.648/0.568, Net-1D 0.647/0.690 (in distribution the two runs agree within 0.005 for every model, on Georgia within 0.024). Changing the subset moves a cell by up to 0.04 at 1 % and up to 0.08 at 5 % (S4 on CODE-15%), always for the from-scratch models or ECG-CPC under shift, and the ranking not at all.

- **This is where pretraining pays.** With 174 labelled PTB-XL records ECGFounder reaches 0.948 in distribution and 0.830 on CODE-15% (two-run means); S4 reaches 0.827 and 0.578, Net-1D 0.856 and 0.617. In distribution the from-scratch models catch up at 5 % (≥ 0.96), under shift they do not: at 5 % S4 and Net-1D are at 0.61 and 0.67 on CODE-15% against 0.888 for ECGFounder; S4 needs the full label set to reach 0.83 and Net-1D never gets past 0.73. The in-distribution curves are nearly flat above 5 % for everyone, the CODE-15% curves are not: label budget matters much more out of domain than in domain, and ECGFounder's advantage under shift (≈ 0.09 at 100 %) grows to 0.21–0.25 at 1 %.
- **Not all FMs are label-efficient.** ECG-CPC behaves like a from-scratch model at 1 % (0.827 in distribution, 0.556 on CODE-15%, 0.729 on Georgia; both repetitions), matches ECGFounder in distribution from 5 % on, but under shift needs 25 % of the labels (0.880) to reach the level ECGFounder has at 5 %. The small SSM pretrained on MIMIC-IV-ECG transfers its features with enough labels (cross-domain table) but is no help in the few-label regime, where the large ECGFounder (HEEDB, supervised pretraining on 150 labels) is.
- Georgia tells the same story with smaller gaps (1 %: ECGFounder 0.926, ECG-JEPA 0.939 vs 0.73–0.80 for the rest; all ≥ 0.96 from 25 % on).
- Power-law fits 1 − AUROC = C·N^(−α) + L₀ (N = labelled records, 5 points, 3 parameters, fitted on the seed-0 runs, so only indicative): in distribution α is 1.1–1.3 for ECG-CPC, S4 and Net-1D (steep, "data-hungry") and 0.7–0.85 for ECGFounder and ECG-JEPA (they start low and improve slowly), floors 0.981–0.993 (R² ≥ 0.98). On CODE-15% ECGFounder has α 0.56 with floor 0.924 (R² 0.98) and ECG-CPC α 0.42 with floor 0.964 (R² 0.98, i.e. it would keep gaining); the S4 and Net-1D curves are too noisy for a fit (R² 0.92 and 0.62, see repetition spread above).
- Caveats: single runs above 5 %; the from-scratch models' CODE-15% numbers carry the ±0.05 run-to-run spread documented above (Net-1D 25 % > 100 % is that noise); every ratio is trained for 100 epochs, so the 1 % runs see 100× fewer gradient steps than the full ones (a fixed-step protocol would favour the small subsets slightly).

## Ablation: CODE-15% evaluation on all record lengths (harm6, trained on PTB-XL, full labels, eval-only)

The CODE-15% test fold used above keeps only records of ≥ 4000 samples (10 s; n = 1361), the upstream convention. Evaluating the same checkpoints (run 0) on the whole test fold (n = 3451, 61 % of them 7 s traces):

| Model | ≥ 10 s only (n = 1361, 3-run mean) | all lengths (n = 3451) |
|---|---|---|
| ECGFounder | 0.916 | 0.957 |
| ECG-CPC | 0.883 | 0.946 |
| S4 | 0.829 | 0.933 |
| Net-1D | 0.699 | 0.896 |
| ECG-JEPA * | 0.982 (run 0: 0.977) | 0.977 |

The ranking is unchanged (ECG-JEPA, pretrained on CODE-15%, is the only model without a gain: 0.977 on both folds for the same run, its 10 s-only number being its own pretraining distribution), but for the PTB-XL-only models the shift is much milder on the full fold: the 7 s traces (the older TNMG acquisition format, see the Chagas section) are the *easy* part of CODE-15% for a PTB-XL-trained model, and the 10 s records carry most of the shift. So "CODE-15% is hard" is really "the 10 s CODE-15% records are hard", which is consistent with the Chagas result that the two record formats are separable from the signal alone. The protocol choice (upstream's length filter) changes the size of the from-scratch models' collapse by a factor of three (Net-1D −0.28 vs −0.09) but not the conclusion.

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

## Calibration, confidence intervals and subgroups (all runs; `src/analysis.py --auto`, `notes/analysis_2026-11-16.csv`, 388 runs)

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
| ECG-JEPA * | 0.977 [0.958, 0.990] | 0.011 | SBRAD 0.021 | 0.992 | 0.961 | 0.976 | 0.985 | 0.979 | 0.898 |
| ECGFounder | 0.913 [0.889, 0.930] | **0.080** | AFIB 0.138 | 0.923 | 0.907 | 0.813 | 0.906 | 0.909 | 0.905 |
| ECG-CPC | 0.885 [0.851, 0.908] | 0.021 | LBBB 0.055 | **0.947** | **0.846** | 0.837 | 0.849 | 0.892 | 0.830 |
| S4 | 0.849 [0.798, 0.882] | 0.023 | AFIB 0.052 | 0.872 | 0.825 | 0.890 | 0.843 | 0.860 | 0.735 |
| Net-1D | 0.729 [0.672, 0.774] | 0.041 | LBBB 0.099 | 0.778 | 0.680 | 0.604 | 0.751 | 0.719 | 0.745 |

Three things appear under shift that are absent in distribution. (1) Calibration breaks for ECGFounder: its macro ECE rises from 0.007 to 0.080 (AFIB 0.138, every label ≥ 0.046) although its AUROC is the best among the clean models — its probabilities are systematically off on the Brazilian device/amplitude scale, while ECG-CPC and S4 stay at ECE ≈ 0.02. (2) A sex gap opens: ECG-CPC 0.947 (f) vs 0.846 (m), Net-1D 0.778 vs 0.680, S4 0.872 vs 0.825; the in-distribution gap for the same models is ≤ 0.005. (3) Age-group reliability diverges by model (ECGFounder loses most on <40, S4 and ECG-CPC on >80). The CIs on CODE-15% are wide (±0.02 to ±0.05) because only 1361 10-s records survive the upstream length cut, so ECGFounder vs ECG-CPC vs S4 are not separable on this single seed; the all-lengths evaluation (`harm6_code15all`, n≈3.4k) and seeds 1–2 are queued. \* ECG-JEPA saw CODE-15% in pretraining.

Other targets (macro ECE, seed 0): SPH 0.018–0.020, CPSC-Extra 0.023–0.032, Georgia 0.034–0.040, CPSC2018 0.052–0.070, Chapman 0.066–0.072, Ningbo 0.089–0.107 for all models — the two Chapman-family sets are the worst-calibrated targets for everyone, i.e. calibration under shift is a property of the target's label prevalence more than of the model, with the single exception of ECGFounder on CODE-15%.

**Chongqing ACS (n=946; 291 female / 655 male; age 40–60 n=227, 60–80 n=607, >80 n=95; <40 too small).** Macro ECE 0.089–0.104 for every model, driven by UA (unstable angina): ECE 0.27–0.40, the other five labels ≤ 0.09 — UA is both the least predictable label and the one where every model is over-confident. CIs are ±0.02, wider than every between-model gap, so the ranking on this task is not statistically resolved by one or two runs. Women are easier than men for every model and both runs (female 0.84–0.87 vs male 0.78–0.82, gap 0.04–0.07), and 40–60-year-olds are the hardest age group (0.75–0.80 vs 0.82–0.85 for 60–80).

Repetitions and reverse direction (2026-11-12, updated 2026-11-16 from `notes/analysis_2026-11-16.csv`): the CODE-15% sex gap is reproducible for the models that have it. Female − male AUROC over the three repetitions: ECG-CPC +0.10 / +0.06 / +0.06, Net-1D +0.10 / +0.11 / +0.08, ECGFounder +0.02 / +0.01 / +0.01, ECG-JEPA +0.03 / +0.01 / +0.02 (seed 0 after the 2026-11-14 re-evaluation); S4 varies with the run (+0.05 / 0.00 / +0.01), consistent with its unstable transfer. The >80 age group stays the weakest for every model in every repetition. Trained on CODE-15% and evaluated on PTB-XL the gap vanishes (−0.004 to −0.009 for all five) and the ECE stays ≤ 0.024, so the subgroup gap is a property of the PTB-XL → CODE-15% direction, not of the models. Calibration on the other targets is dominated by the label-set mismatch: macro ECE 0.06–0.10 on Chapman and Ningbo for every model in both directions (Ningbo has no AFIB label), ≤ 0.03 on CPSC-Extra and SPH.

Error analysis of the CODE-15% sex gap (2026-11-16, `src/sexgap.py`, `outputs/sexgap_2026-11-16.csv`; test fold 776 women / 585 men, mean age 51.6 / 53.1, 4–16 positives per label and sex). Female − male AUROC, mean over the three PTB-XL-trained repetitions:

| Model | macro gap | 1AVB | RBBB | LBBB | SBRAD | AFIB | STACH | within <40 | 40–60 | 60–80 | >80 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ECGFounder | +0.010 | +0.015 | +0.076 | −0.043 | −0.010 | −0.009 | +0.032 | +0.148 | +0.011 | +0.028 | −0.017 |
| ECG-JEPA | +0.021 | 0.000 | +0.029 | +0.022 | +0.037 | −0.011 | +0.048 | −0.019 | +0.024 | +0.020 | +0.003 |
| ECG-CPC | +0.074 | +0.063 | +0.140 | +0.111 | +0.132 | −0.047 | +0.042 | +0.121 | +0.084 | +0.080 | +0.060 |
| S4 | +0.018 | +0.050 | +0.022 | +0.187 | −0.176 | −0.048 | +0.071 | −0.047 | +0.021 | +0.045 | +0.154 |
| Net-1D | +0.098 | +0.100 | +0.206 | +0.238 | +0.005 | −0.084 | +0.121 | −0.036 | +0.103 | +0.140 | +0.114 |

Same test fold, models trained on CODE-15% itself (one run): macro gap +0.009 to +0.029 for all five (ECG-CPC +0.026, Net-1D +0.029). Reading: (1) it is not age: for ECG-CPC and Net-1D the gap is present in every age bin from 40 up (+0.06 to +0.14), and the sexes have the same mean age. (2) It is not one label: for the two affected models the conduction labels 1AVB, RBBB and LBBB (and SBRAD for ECG-CPC) are all worse in men, AFIB is the only label with the opposite sign for everyone. (3) It is the transfer, not the data: trained on CODE-15% the same models show a gap of 0.03 at most on the same records. So what the PTB-XL-trained ECG-CPC and Net-1D fail to transfer are mostly the conduction-block patterns in male CODE-15% recordings, where QRS amplitudes are larger; ECGFounder and ECG-JEPA, whose features are the most robust under this shift, show no such gap. With 4–16 positives per label and sex the per-label cells have CIs of ±0.1 or more, so only the macro gap and its sign pattern are reliable, and they are consistent over three repetitions.

Paired model comparisons (2026-11-16, `src/paired.py`, `outputs/paired_2026-11-16.csv`): 2000 bootstrap resamples of the *same* test records for every model, a model's score per resample = mean over its three repetitions, 95 % percentile CI of the difference. This is the right test for "is A better than B on this test set"; the single-run CIs quoted above are CIs of a level, not of a difference. Differences whose CI excludes zero:

| Setting (n) | Significant orderings | Not separable |
|---|---|---|
| ACS Chongqing (946) | ECG-CPC > ECGFounder (+0.019 [+0.008, +0.030]) and > Net-1D (+0.024); ECG-JEPA > ECGFounder (+0.015 [+0.002, +0.028]) and > Net-1D; S4 > Net-1D (+0.015) | ECG-CPC vs ECG-JEPA (+0.004), ECG-CPC vs S4 (+0.010 [−0.000, +0.020]), S4 vs ECGFounder (+0.009), ECGFounder vs Net-1D (+0.005) |
| PTB-XL harm6 in distribution (2198) | everyone > Net-1D (+0.003 to +0.005); ECG-CPC > ECG-JEPA and > S4 (+0.002) | the four non-baseline models among themselves (≤ 0.002) |
| PTB-XL → CODE-15% shift (1361) | every pair, in the order ECG-JEPA * > ECGFounder > ECG-CPC > S4 > Net-1D; smallest gap ECGFounder − ECG-CPC +0.033 [+0.007, +0.059] | none |
| PTB-XL → Georgia shift (1037) | ECGFounder > S4, ECG-CPC, Net-1D (+0.007 to +0.010); ECG-JEPA > ECG-CPC, Net-1D | ECGFounder vs ECG-JEPA (+0.003), S4 vs ECG-CPC vs Net-1D (≤ 0.003) |
| PTB-XL all, reproduction (2198) | ECG-CPC > every other model (+0.006 to +0.022); everyone > Net-1D | S4 vs ECG-JEPA vs ECGFounder (≤ 0.007) |

Reading: under the CODE-15% shift the whole ranking is statistically solid, including the FM-vs-FM gaps. On the unseen ACS task the only solid statements are that ECG-CPC and ECG-JEPA beat ECGFounder and Net-1D by 0.015–0.024; the S4-vs-FM gaps (≤ 0.010) are not resolved with 946 test ECGs even with three repetitions, so "FMs do not separate from S4 on an unseen task" stands. In distribution ECG-CPC is reliably the best model on PTB-XL (by 0.006 over S4 on all 71 labels, by 0.002 on harm6), while ECGFounder, ECG-JEPA and S4 are tied.

## Pipeline checks
- eval-only smoke test (job 352136): Net-1D best ckpt trained on ptbxl_all re-evaluated on ptbxl_all via `cluster/eval_bench.sh` → 0.92951 agg (training run reported 0.92952). Cross-domain path validated.
- 2026-11-02 after the Lustre recovery (venv `~/myenv`, fresh code clone, rebuilt PTB-XL lbl_itos.pkl): the same eval-only check (job 362115) gives 0.92952 agg / 0.91494 noagg → pipeline identical to before the outage.
- 2026-11-03 ECG-JEPA harm6_ptbxl retrained after its checkpoint was lost: 0.9850 vs 0.985 before (job 365387).

Figures: `python src/figures.py notes/results_2026-11-08.csv figures/`.
