# Results log

Metric: test macro-AUROC, aggregated over 2.5 s windows (paper's "agg"), 95% bootstrap CI where computed. Paper = Table 4 (finetuning) of Al-Masud et al. 2025/ICLR 2026.

## Reproduction (in-distribution, finetuning_linear)

![Reproduction vs paper](../figures/reproduction_ptbxl.png)

| Model | Dataset | Paper | Ours (seed 0) | 95% CI | Notes |
|---|---|---|---|---|---|
| Net-1D | PTB-XL (all, 71) | 0.929 | 0.9295 | 0.919–0.938 | job 352028; training diverged at epoch 60 (val AUROC 0.5 → NaNs), best ckpt = epoch 9 |
| Net-1D | PTB-XL (super, 5) | 0.924 | 0.9237 | – | job 352030 |
| ECGFounder | PTB-XL (all, 71) | 0.934 | 0.9343 | – | |
| ECG-JEPA | PTB-XL (all, 71) | 0.940 | 0.9344 | – | 0.006 below paper; single seed |
| ECGFounder | PTB-XL (super, 5) | 0.935 | 0.9355 | – | |
| S4 | PTB-XL (all, 71) | 0.941 | 0.9426 | – | |
| S4 | PTB-XL (super, 5) | 0.932 | 0.9324 | – | |
| ECG-JEPA | PTB-XL (super, 5) | 0.921 | 0.9254 | – | |

Reproduction summary (2026-11-02): 8 of 8 finished cells within ±0.006 of the paper; S4 > ECGFounder ≈ ECG-JEPA > Net-1D on PTB-XL-all, same ordering as the paper. ECG-CPC pending (jobs 362173-362176).

## Unseen task: Chongqing ACS (6 labels, patient-level split, finetuning_linear, test n=946)

![Chongqing ACS per label](../figures/acs_chongqing.png)

| Model | macro-AUROC | AUPRC | STEMI | NSTEMI | UA | OMI | AMI | CTO |
|---|---|---|---|---|---|---|---|---|
| S4 | 0.827 | 0.578 | 0.927 | 0.807 | 0.794 | 0.863 | 0.887 | 0.686 |
| ECG-JEPA | 0.825 | 0.586 | 0.923 | 0.769 | 0.817 | 0.867 | 0.873 | 0.702 |
| ECGFounder | 0.814 | 0.550 | 0.925 | 0.764 | 0.774 | 0.851 | 0.866 | 0.702 |
| Net-1D | 0.808 | 0.548 | 0.912 | 0.790 | 0.809 | 0.838 | 0.870 | 0.631 |

## Cross-domain (harm6, trained on PTB-XL, eval-only elsewhere, finetuning_linear)

![Cross-domain transfer](../figures/xdomain_harm6.png)

| Model | PTB-XL (in-dist) | → CODE-15% (n=1361, to verify) | → SPH (n=2577) |
|---|---|---|---|
| ECG-JEPA | 0.985 | 0.984 | 0.990 |
| ECGFounder | 0.986 | 0.913 | 0.994 |
| S4 | 0.986 | 0.849 | 0.993 |
| Net-1D | 0.982 | 0.729 | 0.993 |

CODE-15% transfer spread (0.73–0.98) is the key finding so far, but the test size (1361) and the 400 Hz → 500 Hz handling must be verified before trusting it. SPH transfer is uniformly easy.

harm6 (6 harmonized labels, PTB-XL in-distribution, finetuning_linear): Net-1D 0.982, ECGFounder 0.986, ECG-JEPA 0.985 (no paper reference; our task). S4 and Chongqing-ACS numbers: see `outputs/results.csv` once collected (maint job 354848).

Paper reference values (finetuning, macro-AUROC):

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

## Subgroups / calibration (Net-1D, PTB-XL all)
sex: female 0.933 (n=1132), male 0.924 (n=1066); age <40 0.898, 40-60 0.935, 60-80 0.925, >80 0.894. Pooled ECE 0.002 (dominated by negatives in 71-label multi-hot → switch to per-label / positive-weighted ECE).

## Pipeline checks
- eval-only smoke test (job 352136): Net-1D best ckpt trained on ptbxl_all re-evaluated on ptbxl_all via `cluster/eval_bench.sh` → 0.92951 agg (training run reported 0.92952). Cross-domain path validated.
- 2026-11-02 after the Lustre recovery (venv `~/myenv`, fresh code clone, rebuilt PTB-XL lbl_itos.pkl): the same eval-only check (job 362115) gives 0.92952 agg / 0.91494 noagg → pipeline identical to before the outage.

Figures: `python src/figures.py notes/results_2026-11-02.csv figures/` (CSV produced by `src/collect.py` on the cluster).
