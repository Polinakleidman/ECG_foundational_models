# Progress report, 10 Nov 2026 (week 4 of 8)

Shared copy (editable, for instructor/TAs): https://claude.ai/artifact/GsQJbwUbggNYrHzn6XrkJd

## Status at a glance

Week 4 of 8 (weeks counted from 19 Oct 2026); ahead of the proposal timeline. Week-4 deliverable (in-distribution reproduction) complete; week-5 deliverables complete except Chagas; one of two week-6 deliverables (calibration + subgroups) done. Paper Table 4 reproduced in 35/35 open-data cells, 31 within ±0.01. Cross-domain grid (5 models × 8 targets) and Chongqing ACS (5 models × 3 repetitions) finished; calibration, bootstrap CIs and sex/age subgroups computed for all 128 runs.

Behind or at risk: Chagas, label efficiency, CODE-15% as source and remaining repetitions are coded, tested and queued (214 jobs) but wait for GPUs (student partition fully allocated by other users most of each day since 4 Nov). ECG-FM not set up (separate fairseq env; pretrained on several target datasets; lowest priority).

## Timeline: proposal vs actual

| Week | Planned | Actual |
|---|---|---|
| 2–3 | Data, label map, S4 + ECG-CPC on PTB-XL, FM wrappers | Done except ECG-FM wrapper |
| 4 | In-distribution reproduction on all sets; CNN baseline | Done: 5 × 7 fine-tuned, 5 frozen, Net-1D trained |
| 5 | Cross-domain; Chongqing ACS; Chagas | Cross-domain + ACS done (repetitions running); Chagas queued |
| 6 | Label efficiency under shift; calibration + subgroups | Calibration + subgroups done (128 runs); label efficiency (80 jobs) queued |
| 7 | Milestone report; ablations, error analysis | Two ablations queued; report not started |
| 8 | Final report, presentation, GitHub | Not started; repo/tables/figures maintained in git |

## What is done

- **Reproduction**: 35/35 Table-4 cells, 31 within ±0.01; frozen row within ±0.004. Systematic discrepancy only on CPSC-Extra (3 runs, std ≤ 0.004): ECGFounder 0.889 vs 0.906, ECG-JEPA 0.883 vs 0.897, ECG-CPC 0.868 vs 0.898; S4 matches (0.846 vs 0.852). Headline holds: FMs do not beat S4 in distribution (PTB-XL all: ECG-CPC 0.947, S4 0.943, ECGFounder 0.934, ECG-JEPA 0.934, Net-1D 0.930).
- **Upstream bugs patched** (documented deviations): CPSC2018 label column, Ningbo 68-vs-66 classes, PTB-XL placeholder path.
- **Cross-domain (harm6, trained on PTB-XL)**: within China/USA 0.94–0.99 for all, spread ≤ 0.02. CODE-15% is the only real shift: ECGFounder 0.913, ECG-CPC 0.885, S4 0.849, Net-1D 0.729 (ECG-JEPA 0.984 but pretrained on CODE-15%/Chapman/Ningbo). ECGFounder repetition within 0.007.
- **Chongqing ACS** (3 repetitions): ECG-CPC 0.832, ECG-JEPA 0.825, S4 0.823, ECGFounder 0.813, Net-1D 0.807; range ≤ 0.008; neighbouring gaps < ±0.02 CI.
- **Calibration + subgroups (128 runs)**: in distribution macro ECE ≤ 0.010, sex gap ≤ 0.014, >80 weakest age group (−0.03 to −0.04) for all. Under CODE-15% shift: ECGFounder ECE 0.007 → 0.080 (AF 0.138); sex gap opens (ECG-CPC 0.947 f / 0.846 m; Net-1D 0.78/0.68; S4 0.87/0.83). ACS: UA over-confident for all (ECE 0.27–0.40); all models better on women (0.04–0.07).
- **Infrastructure**: self-resubmitting queue under the 4/2 QoS limit, bad-GPU-node guard, project migrated to NFS home after Lustre OST failures (30 Oct, 3 Nov); CSV snapshots, scripted figures, git.

## Not done yet (all coded and queued; ~130 GPU-h)

| Item | Week | State | GPU-h |
|---|---|---|---|
| Cross-domain repetitions (runs 2, 3) | 5 | 5/10 trainings, 8/70 evals done | ~20 |
| CODE-15% as source (10 folds, 50 epochs) + reverse transfer | 5 | queued | ~25 |
| Chagas (CODE-15% → SaMi-Trop sensitivity, PTB-XL specificity) | 5 | queued; 620 positives in 34.5k training records | ~25 |
| Label efficiency 1/5/10/25 % × 5 models × 3 targets | 6 | 80 jobs queued | ~30 |
| Ablation: CODE-15% eval on all record lengths | 7 | 5 jobs queued | ~1 |
| PTB-XL all repetitions | 4 | queued, lowest priority | ~30 |
| ECG-FM | 2–3 | not started (fairseq env; leakage) | ~40 if included |
| Reports, presentation, repo clean-up | 7–8 | not started | — |

## Ahead / behind, and why

- Ahead on reproduction and analysis: released code holds the full pipeline; the work was data prep, bug-finding and the automatic queue; calibration/CI/subgroups are CPU post-processing run once for all runs.
- Ahead on cross-domain and ACS: evaluation reuses checkpoints (5–15 min vs 1.5–9 h training); Chongqing data available on time.
- Behind on everything needing new training: compute. Proposal assumed 12 dedicated A100s; reality is a shared 52-GPU student partition saturated by day, 4 submitted / 2 running / 12 h limits, professors' QoS unavailable; plus ~3 days lost to Lustre failures.
- ECG-FM deferred deliberately (fairseq env, slowest model, pretraining leakage); week 7 if GPU allows, else stated as limitation.
- Deviations: CODE-15% training on 10/98 folds + 50 epochs; label efficiency 1/5/10/25 % instead of down to 1/128; Chagas keeps all record lengths (95 % of positives are in short traces); repetitions are unseeded re-runs (upstream seeds nothing).

## Risks and next steps

- GPU availability (main): ~130 GPU-h ≈ 2–3 weeks at daytime rate, 3–4 days at night rate. Fallback: label efficiency for 3 models, drop ECG-FM.
- Statistical resolution: CODE-15% CIs ±0.02–0.05 (n=1361), ACS ±0.02; all-lengths eval and repetitions address it.
- Weeks 4–5 drain queue and update tables; week 6 label-efficiency fits C·N^(−α)+L₀ and CODE-15% sex-gap error analysis; week 7 milestone report (+ ECG-FM if possible); week 8 final report, presentation, public repo.
