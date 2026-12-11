---
title: "ECG foundation models across datasets: a reproduction, and what the largest distribution shift is made of"
author: "Polina Kleidman"
date: "CBIO7401 Deep Learning for Biomedical and Personalized Medicine, MBZUAI, Fall 2026"
---

**Abstract.** Foundation models for the electrocardiogram (ECG) are pretrained on millions of recordings and are expected to transfer better than models trained from scratch. The benchmark of Al-Masud et al. (ICLR 2026) tests them with training and test data taken from the same dataset. I reproduce its adult ECG interpretation results on open data and then test the same models on recordings from other hospitals. Two models are trained from scratch (S4, Net-1D) and four pretrained encoders are fine-tuned (ECG-CPC, ECGFounder, ECG-JEPA, ECG-FM); 43 of the 49 reproduced cells are within 0.01 AUROC of the paper. Across nine test sets from four countries and six shared diagnostic labels, models fine-tuned on the German PTB-XL dataset lose little, with one exception. On the benchmark's Brazilian CODE-15% test fold the models trained from scratch fall from 0.98 to 0.70–0.83 macro-AUROC while the foundation models keep 0.88–0.98, which reads as robustness bought by pretraining. It is an artefact. The 10-second CODE-15% records carry a constant offset of about 1 mV in each lead, and the benchmark's length filter selects exactly these records. Subtracting the mean of every input crop, with the trained weights unchanged, brings all six models to 0.96–0.98; after that, S4 trained from scratch cannot be separated statistically from ECGFounder and ECG-JEPA. The loss of calibration and the sex gap seen under the shift disappear with the offset. ECG-FM was unaffected because its first layer normalises every lead, ECG-JEPA because CODE-15% was part of its pretraining data. On two tasks that no model was pretrained for, ECG-FM leads on acute coronary syndrome by 0.015–0.039 (0.025 over S4), and for Chagas disease every training design available on public data contains a shortcut that in-distribution metrics do not reveal. Pretraining pays clearly in one setting: with 174 labelled records ECGFounder reaches 0.948 where S4 reaches 0.827.

# 1 Introduction

An ECG model that is deployed meets recordings from a hospital, a device and a population it was not trained on. Foundation models (FMs), encoders pretrained on large unlabelled or weakly labelled ECG collections and then fine-tuned for a task, are promoted as the answer to this problem. Al-Masud, Lopez Alcaraz and Strodthoff [1] published the most thorough comparison so far: eight FMs and two supervised baselines on 26 tasks from 12 public datasets. Their summary is sober. Three FMs beat the supervised baselines on adult ECG interpretation, the small ECG-CPC model does as well as models twenty times its size, and pretraining reduces the number of labels needed by a factor of 3 to 9.

Every number in that benchmark is measured in distribution: the training, validation and test folds come from the same dataset. The question a clinical user would ask next is left open. If a model is fine-tuned on one dataset and tested on another, do the pretrained encoders hold up better than a network trained from scratch?

This project reproduces the adult ECG interpretation part of the benchmark on openly available data and extends it in four directions:

1. **Transfer across datasets.** Six diagnostic labels that exist in every dataset are harmonised, and each model fine-tuned on one dataset is evaluated, without further training, on eight others from Germany, Brazil, China and the USA.
2. **Diagnosis of the shift.** The one large drop found in step 1 is traced to its cause in the signal, and removed.
3. **Tasks outside every model's pretraining.** Acute coronary syndrome on a dataset published in 2026, and Chagas disease.
4. **Label efficiency, calibration and subgroups.** Training on 1–25 % of the labels; expected calibration error; performance by sex and age.

The main findings are these.

- The reproduction holds: 43 of 49 cells are within 0.01 AUROC of the paper (Section 3).
- Transfer between datasets from Germany, China and the USA costs at most a few hundredths of AUROC for every model, pretrained or not (Section 4.1).
- The single large shift, PTB-XL → CODE-15%, is a recording-format artefact, a per-lead baseline offset in one export format. Removing it at test time closes the gap between models trained from scratch and FMs. The apparent ranking of models by robustness was a ranking of how each model treats the baseline of its input (Sections 4.2–4.6).
- In-distribution metrics do not detect shortcut learning. Chagas models with AUROC 0.86–0.95 on their own test fold fail on data recorded in a different format, and for the self-reported labels the same offset is the feature that inverts their predictions (Section 5.2).
- Pretraining gives a large advantage when few labels are available, and the advantage is the same on another dataset once the offset is removed (Section 6).

# 2 Setup

## 2.1 Models

Table 1 lists the six models. S4 and Net-1D are the paper's supervised baselines and are trained here from random initialisation on every task. The four FMs are the public checkpoints, fine-tuned with all weights trainable. ECG-FM is part of the benchmark, but its wrapper is commented out in the released code because it depends on a separate library (fairseq-signals) and an older Python version; I restored it in a second environment and checked that all 207 encoder tensors of the checkpoint are loaded.

**Table 1.** Models. Parameter counts and pretraining data as in Table 1 of [1].

| Model | Architecture | Parameters | Pretraining objective | Pretraining data |
|---|---|---|---|---|
| S4 [2] | structured state-space model | 2.2 M | none | none |
| Net-1D | convolutional network | 33.8 M | none | none |
| ECG-CPC [1] | state-space model | 3.8 M | contrastive predictive coding | HEEDB (10.7 M ECGs) |
| ECGFounder [3] | convolutional network | 33.8 M | supervised, 150 labels | HEEDB (10.7 M ECGs) |
| ECG-JEPA [4] | transformer | 87.2 M | joint-embedding prediction | Chapman, Ningbo, CODE-15% |
| ECG-FM [5] | transformer (wav2vec 2.0) | 93.9 M | masked modelling, contrastive | MIMIC-IV-ECG, PhysioNet 2021 sets § |

§ PTB-XL, Chapman, Ningbo, CPSC2018, CPSC-Extra and Georgia. Net-1D is the backbone of ECGFounder, trained from scratch. The parameter counts are the paper's; counted in my runs with the six-label head the models have 2.1 M (S4), 30.7 M (Net-1D), 2.9 M (ECG-CPC), 33.8 M (ECGFounder), 87.2 M (ECG-JEPA) and 92.2 M (ECG-FM) parameters, so the comparison of Net-1D with the FMs is one of pretraining and not of model size: only S4 and ECG-CPC are small.

Two of the FMs were pretrained on datasets that also serve as evaluation targets here. Those cells are marked in the tables, because a model cannot be said to generalise to data it has already seen.

## 2.2 Data

Only data that can be downloaded without a credentialing process are used (Table 2); MIMIC-IV-ECG is therefore excluded. All recordings are 12-lead resting ECGs.

**Table 2.** Datasets. Test n is the size of the held-out fold used for the six shared labels.

| Dataset | Country | Records | Rate | Test n | Role |
|---|---|---|---|---|---|
| PTB-XL [6] | Germany | 21,799 | 500 Hz | 2,198 | training, evaluation |
| CODE-15% [7] | Brazil | 345,109 | 400 Hz | 1,361 (10 s), 3,451 (all) | training, evaluation, Chagas |
| CODE-test [7] | Brazil | 827 | 400 Hz | 826 | evaluation only; labels by cardiologists |
| SaMi-Trop [8] | Brazil | 1,631 | 400 Hz | 1,631 | Chagas, confirmed positives |
| SPH [9] | China | 25,770 | 500 Hz | 2,577 | training, evaluation |
| Chapman [10] | China | 10,646 | 500 Hz | 1,064 | training, evaluation |
| Ningbo [11] | China | 34,808 | 500 Hz | 3,485 | training, evaluation |
| CPSC2018, CPSC-Extra [11] | China | 6,877, 3,453 | 500 Hz | 691, 343 | training, evaluation |
| Georgia [11] | USA | 10,338 | 500 Hz | 1,037 | training, evaluation |
| Chongqing ACS [12] | China | 17,958 ¶ | 500 Hz | 946 | acute coronary syndrome |

¶ The labelled part of the 19,955 released recordings.

## 2.3 Training and evaluation protocol

The protocol is the paper's, run with the released code. Every model receives crops of 2.5 s (ECG-FM 5 s, ECG-JEPA 10 s, the lengths their checkpoints expect), resampled to the rate the model was built for, in millivolts and without any normalisation. Fine-tuning uses AdamW with learning rate $10^{-3}$ on the classification head and 10 and 100 times smaller rates on the upper and lower parts of the encoder, batch size 64, at most 100 epochs. The test model is the checkpoint with the best validation AUROC. At test time the predictions for all crops of a record are averaged. The metric is the macro-average over labels of the area under the ROC curve (macro-AUROC). Folds are the stratified folds of the released preprocessing: the last fold is the test set, the one before it the validation set.

## 2.4 Six shared labels and evaluation across datasets

Each dataset has its own label vocabulary, from 9 classes (CPSC2018) to 71 (PTB-XL), so a model trained on one cannot be scored on another directly. I use the six labels of CODE-15%, which can be identified in every dataset: first-degree atrioventricular block (1AVB), right and left bundle branch block (RBBB, LBBB), sinus bradycardia (SBRAD), atrial fibrillation (AFIB) and sinus tachycardia (STACH). Appendix A gives the mapping from each vocabulary. A model is trained on the six labels of a source dataset; its best checkpoint is then evaluated on the test fold of every other dataset. No target recording or label is used for training, model selection or threshold setting. Ningbo has no atrial fibrillation label, so its macro-AUROC averages five labels.

## 2.5 Statistics, repetitions and deviations

Confidence intervals are 95 % percentile intervals from 1000 bootstrap resamples of the test records. Two models are compared with a paired bootstrap (2000 resamples, the same resampled records for both models, each model's score being the mean over its repetitions); a difference is called significant when its interval excludes zero. Calibration is measured by the expected calibration error (ECE, 15 bins) per label, averaged over labels. The headline cells are repeated three times with independent initialisations; the released code does not fix seeds, so repetitions are independent runs. The number of runs behind every table row is given in square brackets.

Deviations from the paper's protocol: (i) training on CODE-15% uses 10 of its 98 training folds (13,455 records after the benchmark's length filter) and 50 epochs, because the full set does not fit the 12-hour job limit of the cluster; the test fold is the paper's; (ii) label efficiency is measured at 1, 5, 10 and 25 % of the labels.

Two things happened during the project that a reader should know. First, a storage failure on the cluster left 29 % of the Ningbo records and 1–2 % of the CPSC2018 and CPSC-Extra records unreadable at preprocessing, which I noticed only when counting records for Table 2. The three datasets were downloaded again and verified against the PhysioNet checksums, and every training and evaluation that touches them was repeated; all numbers in this report are computed on the complete copies. Second, the final 191 runs were also computed on a second cluster, from a self-contained copy of the code, the two Python environments, the checkpoints and the preprocessed data; the repeated Ningbo and CPSC cells are taken from there. The two clusters agree: 44 evaluations of identical checkpoints were computed on both, 39 give the same macro-AUROC to four decimals and the largest difference is 0.0002.

**Variation between repetitions.** Fifteen trainings ended up being run on both clusters, which gives an independent second run for cells that otherwise have one. On their own test fold the two runs differ by a median of 0.002 macro-AUROC and by at most 0.010, with one exception (a Chagas model, 0.050). Evaluated on another dataset, the same pairs of models differ by a median of 0.003, in 13 of 36 cases by more than 0.01, and by up to 0.074. Where both runs exist the tables show their mean. For the remaining single-run cells, a difference of 0.01 in distribution or 0.03 under transfer is within what a second run would change.

In total the study comprises 905 runs (207 trainings, the rest evaluations of stored checkpoints) each on a single GPU: NVIDIA A100 on the first cluster and H200 on the second.

# 3 Reproduction

Table 3 compares the reproduction with Table 4 of the paper.

**Table 3.** In-distribution fine-tuning, macro-AUROC, ours / paper. The number of repetitions is given in brackets where it is larger than one.

<!-- table:reproduction -->

<!-- table:reproduction_note -->

The paper's main in-distribution conclusion is confirmed. On PTB-XL the only pretrained model ahead of S4 is ECG-CPC, the smallest one, by 0.006 (paired bootstrap interval [0.002, 0.012]); ECGFounder, ECG-JEPA and S4 cannot be separated, and ECG-FM is 0.018 below S4 ([0.011, 0.025], five runs). Run-to-run standard deviation on PTB-XL is at most 0.004. On the three small datasets (CPSC2018, CPSC-Extra, Georgia; 3,400–10,300 records) ECG-CPC, ECGFounder and ECG-JEPA lead S4 by 0.008–0.058, and on Ningbo (34,800 records) by 0.010–0.016. ECG-FM does not share this lead: it is within 0.006 of S4 on CPSC2018 and Ningbo and 0.011 below it on CPSC-Extra.

CPSC-Extra is the one place where the reproduction disagrees with the paper beyond the noise between runs. Three repetitions give standard deviations of at most 0.005, yet ECG-CPC is 0.031 and ECGFounder 0.030 below the published values, ECG-FM 0.030 below in its single run, and Net-1D 0.025 above, while S4 and ECG-JEPA agree (0.843 against 0.852, 0.901 against 0.897). The test fold has 343 records and 33 classes, and the bootstrap interval of one cell is about ±0.035 wide, so a different assignment of records to folds is enough to produce differences of this size. The incomplete copy of the dataset used earlier in the project (Section 2.5) demonstrates it: it lacked 76 records, the folds came out differently, and on it ECGFounder scored 0.889 and ECG-JEPA 0.883. Whether the folds of the paper are the ones that the released preprocessing gives me, I cannot check.

With frozen encoders and a trained head on PTB-XL, all six models reproduce the paper within 0.004: S4 0.938 (paper 0.941), ECG-JEPA 0.938 (0.934), ECG-CPC 0.933 (0.931), ECGFounder 0.928 (0.927), Net-1D 0.925 (0.929), ECG-FM 0.880 (0.884).

Two faults in the released code had to be repaired to run the benchmark: the CPSC2018 branch reads a label column that the preprocessing does not write, and the configuration of ECG-CPC contains a placeholder path. For scoring across datasets one convention was changed: the released metric assigns an AUROC of 0.5 to a label without positive test records, whereas here such labels are left out of the macro-average. All changes are applied by one script (`src/patch_upstream.py`) and listed in Appendix B.

# 4 Transfer across datasets

## 4.1 Eight targets, one of them hard

Table 4 gives the six-label macro-AUROC of the models fine-tuned on PTB-XL, on the PTB-XL test fold and on eight other test sets.

**Table 4.** Models fine-tuned on PTB-XL (six shared labels), evaluated without further training. Means of three runs; ECG-FM one run where marked (1). Raw input as in the benchmark protocol.

<!-- table:xdomain -->

‡ ECG-JEPA takes 10 s input and is scored on the 287 ten-second CODE-test records only. CODE-15%, Chapman and Ningbo were part of ECG-JEPA's pretraining data; Chapman, Ningbo, Georgia, CPSC2018 and CPSC-Extra part of ECG-FM's.

On four targets (SPH, Chapman, Ningbo, Georgia) every model reaches 0.97–0.99 and the models differ by at most 0.02. The two CPSC sets are harder (0.88–0.95), for pretrained and from-scratch models alike; on CPSC2018 the two models trained from scratch are in fact at the top (0.943 and 0.945 against 0.933–0.941). The two Brazilian sets are different. On the CODE-15% fold S4 drops to 0.829 and Net-1D to 0.699, with large variation between runs (S4: 0.768, 0.849, 0.870), while ECGFounder keeps 0.916 and ECG-FM and ECG-JEPA 0.97–0.98. The paired bootstrap separates every pair of models on this fold except the two at the top: ECG-JEPA and ECG-FM differ by 0.006 (95 % interval [−0.001, 0.014]). CODE-test shows the same ordering with smaller gaps.

The pattern does not depend on the training source (Table 6b, rows "raw"): trained on SPH, the from-scratch models fall to 0.63–0.66 on CODE-15% and ECGFounder stays at 0.94. For most of the project this was its central result: pretrained encoders are robust to a shift that breaks models trained from scratch, whatever the source dataset.

## 4.2 What is different about the CODE-15% records

Before accepting that reading I measured what the models receive. Table 5 gives signal statistics of the test folds, in millivolts as stored by the benchmark's preprocessing.

**Table 5.** Signal statistics (medians over up to 1500 test records). Baseline offset: absolute mean of a lead over the record, averaged over leads. QRS amplitude: peak-to-peak range of lead II after a 0.5 Hz high-pass filter.

| Dataset | Record length | Baseline offset (mV) | QRS amplitude (mV) |
|---|---|---|---|
| PTB-XL, SPH, Chapman, Ningbo, Georgia, CPSC2018, CPSC-Extra, Chongqing | 10–12 s | 0.000–0.007 | 0.81–0.96 |
| CODE-15%, 10 s records | 10.2 s | **0.991** | 1.74 |
| CODE-15%, 7 s records | 7.3 s | 0.005 | 1.87 |
| CODE-test | 7.3 s (median) | 0.005 | 1.73 |
| SaMi-Trop | 10.2 s | **0.521** | 1.51 |

Eight datasets from three countries and many devices agree with each other. The Brazilian recordings, which all come from the Telehealth Network of Minas Gerais, differ in two ways. Their amplitude is about twice as large, which is an export convention and not physiology. And the records exported with a length of 10 s carry a constant offset of about 1 mV per lead: 99.2 % of the 131,954 ten-second CODE-15% records exceed 0.5 mV in at least one lead, against 9.2 % of the 213,155 seven-second records. The benchmark keeps only records of at least 4000 samples, so its CODE-15% test fold (n = 1,361) consists entirely of offset-carrying records. A healthy QRS complex is about 1 mV high; the models were asked to read recordings shifted by the height of the signal they look for. Figure 1 shows one typical record of each kind.

![Lead II of one typical test record per group (the record closest to the group medians of baseline offset and amplitude), four seconds from the middle of the record, in millivolts as the models receive it. The dashed grey line marks zero.](../figures/offset_example.png){width=100%}

## 4.3 Removing the offset removes the shift

If the offset is the cause, removing it must restore the models. I evaluated the stored PTB-XL checkpoints again, changing only the input: each test crop is transformed before it reaches the network, and no label or statistic of the target labels is used. Five transformations separate the candidate causes (Table 6a and Figure 2).

![Macro-AUROC on the CODE-15% 10 s test fold of models fine-tuned on PTB-XL, for four treatments of the test input. The weights are identical in all four columns.](../figures/input_alignment.png){width=92%}

**Table 6a.** Models fine-tuned on PTB-XL, CODE-15% 10 s test fold (n = 1,361), by input treatment.

<!-- table:alignment -->

**Table 6b.** The same fold for three training sources, raw and aligned (per-crop mean removed, amplitude × 0.5).

<!-- table:sources -->

Subtracting each lead's mean within the crop is enough. Every PTB-XL-trained model then reaches 0.96–0.98, the level of the same architectures trained on CODE-15% itself (0.967–0.984). Halving the amplitude in addition changes at most 0.008. The result does not depend on the source: S4 trained on SPH goes from 0.626 to 0.973, Net-1D trained on Chapman from 0.789 to 0.961, and all fifteen source-by-model cells end at 0.96–0.98.

Three further observations support the interpretation.

*The standard correction does not work.* Matching the mean and standard deviation of each lead at the level of the dataset, the usual remedy for a change of device, leaves S4 at 0.877 and Net-1D at 0.840. The offset differs from record to record and from lead to lead, so subtracting one number per lead leaves most of it in place. The correction has to be applied to each record.

*The transformations do nothing where there is no mismatch.* On the PTB-XL test fold, removing the crop mean changes no model by more than 0.001 and per-crop z-scoring by at most 0.002; dataset-level matching on Georgia changes at most 0.002 (Appendix C). The alignment removes a nuisance and adds no information.

*The effect follows the export format, not the labels.* CODE-test contains 826 recordings from the same network with labels agreed by cardiologists. Its 287 ten-second records carry the offset (median 0.75 mV) and its 537 seven-second records do not (0.004 mV). On the ten-second records alone the PTB-XL-trained models repeat the CODE-15% result (S4 0.837, Net-1D 0.749, ECG-CPC 0.891, ECGFounder 0.934), whereas models trained on CODE-15% reach 0.973–0.989 on them (Table 7). Label noise in CODE-15%, whose labels come from routine reports, is therefore not the explanation. With per-crop z-scoring the PTB-XL-trained models reach 0.990–0.995 on all CODE-test records, the level of models trained inside the network.

**Table 7.** CODE-test (cardiologist labels; n = 826, ECG-JEPA 287).

<!-- table:codetest -->

## 4.4 Why three models were unaffected

*ECG-FM* is invariant by construction. Its first block is a convolution without bias followed by a normalisation of every channel over time. I checked this numerically: adding 1 mV to every lead changes its encoder output by a factor of $2\cdot10^{-5}$, and doubling the amplitude by 0.2 %. Its AUROC on the CODE-15% fold is the same to four decimals with and without alignment. This is the only place in the project where robustness can be traced to a specific component, and that component is a normalisation layer, not pretraining. *ECG-JEPA* was pretrained on CODE-15% and has seen these records. *ECGFounder* tolerates part of the offset (0.916 raw, 0.980 after centring). S4, Net-1D and ECG-CPC have no such mechanism, and during fine-tuning on PTB-XL they never saw a baseline far from zero. The opposite direction fits this account: models trained on the ten-second CODE-15% records, where the offset varies from record to record, lose only 0.01–0.03 on PTB-XL (0.951–0.977), since such a model has to learn to ignore the baseline.

*The sensitivity comes with the pretrained weights.* With the encoder frozen and only a linear head trained on PTB-XL (Table 7b), ECG-CPC and ECGFounder do almost as well as when fine-tuned, in distribution and on Georgia, SPH and CODE-test. They also show the same drop on raw CODE-15% input (0.897 and 0.910) and the same recovery on aligned input (0.980 and 0.974). Fine-tuning on offset-free recordings therefore did not create the sensitivity. Frozen ECG-JEPA is unaffected (0.983). Frozen ECG-FM is invariant, as it must be (0.957 with and without alignment), but its features are weaker without fine-tuning: 0.909 on Georgia and 0.934 on SPH against 0.968 and 0.992.

**Table 7b.** Frozen encoder with a linear head trained on PTB-XL (means of two runs), next to the fine-tuned models.

<!-- table:frozen_shift -->

## 4.5 Model comparison after alignment

**Table 8.** Paired bootstrap on the CODE-15% 10 s fold and on CODE-test; differences in macro-AUROC with 95 % intervals.

```{=latex}
\begin{center}\footnotesize
\begin{tabular}{@{}p{3.4cm}p{7.9cm}p{4.9cm}@{}}
\toprule
Test input & Significant differences & Not separable \\
\midrule
CODE-15\%, raw & ECG-JEPA (+0.066) and ECG-FM (+0.060) $>$ ECGFounder $>$ ECG-CPC (+0.033) $>$ S4 (+0.054) $>$ Net-1D (+0.129) & ECG-JEPA and ECG-FM (+0.006 [$-$0.001, 0.014]) \\
CODE-15\%, crop mean removed & ECG-JEPA $>$ ECG-CPC (+0.008 [0.000, 0.018]); S4 $>$ Net-1D (+0.015 [0.000, 0.039]) & ECG-JEPA, ECGFounder and S4 (differences $\le$ 0.004); all other pairs, including ECG-FM against every other model (differences $\le$ 0.013) \\
CODE-test, raw (without ECG-JEPA) & ECG-FM $>$ ECGFounder (+0.016) $>$ ECG-CPC (+0.026) $>$ S4 (+0.018 [0.000, 0.040]) & S4 and Net-1D; ECG-CPC and Net-1D \\
CODE-test, per-crop z-score (without ECG-JEPA) & ECGFounder, S4, Net-1D $>$ ECG-CPC (+0.004 to +0.005) & ECGFounder, S4 and Net-1D (differences $\le$ 0.001); ECG-FM and every other model (differences $\le$ 0.003) \\
\bottomrule
\end{tabular}
\end{center}
```

On raw input the ranking is resolved below the top pair, and it places the FMs above the models trained from scratch. With the offset removed, S4 trained from scratch on 17,418 PTB-XL records cannot be distinguished from ECGFounder, pretrained on 10.7 million ECGs, on either Brazilian test set, and ECG-FM, the model least affected by the offset, cannot be distinguished from S4 either (+0.002 in favour of S4 on CODE-15%, interval [−0.005, 0.009]).

## 4.6 Calibration and subgroups under the shift

The offset also explains two secondary effects that would otherwise be reported as findings about fairness and reliability under distribution shift (Figure 3).

![Left: expected calibration error (macro over labels). Right: difference in macro-AUROC between female and male patients. Models fine-tuned on PTB-XL, evaluated in distribution, on the raw CODE-15% fold and on the aligned CODE-15% fold.](../figures/shift_calibration.png){width=100%}

On raw CODE-15% input the calibration error of ECGFounder rises from 0.007 to 0.078 and that of Net-1D to 0.065; a predicted probability of 0.9 from these two models corresponds to an observed frequency of 0.05–0.2. With aligned input all six models are at 0.011–0.013, close to their in-distribution values (0.007–0.012). On raw input a sex gap opens for Net-1D (+0.098 AUROC in favour of women) and ECG-CPC (+0.074). After alignment the gap is +0.016 to +0.032 for all six models, the same as for models trained on CODE-15% itself (+0.009 to +0.029), so it is a property of this small test fold (4–16 positive records per label and sex) and not of the transfer. One subgroup result survives: patients older than 80 remain the weakest group after alignment (0.93–0.95 against 0.97–0.98 overall), as they are in distribution on PTB-XL.

A smaller calibration error does remain under transfer. From SPH and Chapman the aligned models have an ECE of 0.03–0.06 on CODE-15%, and PTB-XL-trained models 0.035–0.043 on Georgia. It is the same for all architectures and follows the difference in label prevalence between source and target.

# 5 Tasks outside every model's pretraining

## 5.1 Acute coronary syndrome

The Chongqing dataset [12] was published in 2026, after all checkpoints: ten-second ECGs of patients who underwent coronary angiography, labelled from the discharge diagnosis and the angiogram. The six labels are ST-elevation and non-ST-elevation myocardial infarction (STEMI, NSTEMI), unstable angina (UA), acute myocardial infarction (AMI, the union of the first two), occlusion myocardial infarction (OMI, an acutely occluded culprit vessel) and chronic total occlusion (CTO). Models are trained and tested on a patient-level split.

**Table 9.** Chongqing acute coronary syndrome, six labels, test n = 946.

<!-- table:acs -->

ECG-FM is first, with five runs between 0.842 and 0.856. The paired bootstrap, which resamples the test patients and averages each model over its runs, puts it ahead of every other model: by 0.015 over ECG-CPC (interval [0.003, 0.029]), 0.020 over ECG-JEPA, 0.025 over S4 ([0.013, 0.038]) and 0.034–0.039 over ECGFounder and Net-1D. Among the other five, ECG-CPC and ECG-JEPA are ahead of ECGFounder and Net-1D (by 0.015–0.024) and S4 is ahead of Net-1D; ECG-CPC, ECG-JEPA and S4 cannot be separated. This is the one result of the project in which a foundation model beats the supervised baselines on new data beyond the variation between runs, and the margin over S4 is 0.025. It is also specific to one model: ECGFounder, pretrained on more recordings than ECG-FM, is 0.009 below S4. All six models are over-confident on unstable angina (ECE 0.25–0.40 against at most 0.11 on the other labels; one ECG-FM run has 0.09) and score higher on women than on men, ECG-FM by 0.00–0.02 and the others by 0.02–0.07. ECG-FM reaches its best validation AUROC within the first four epochs (the selected checkpoints of three runs are from epochs 2, 3 and 4), whereas the other models are selected late in training.

## 5.2 Chagas disease: good metrics, wrong feature

Chagas cardiomyopathy is the subject of the 2025 PhysioNet Challenge. Public data offer two kinds of labels: self-reported Chagas status in CODE-15% (about 2 % positive) and 1,631 serologically confirmed patients in SaMi-Trop, a cohort without negatives.

*Self-reported labels.* Models trained on CODE-15% reach an AUROC of 0.855–0.885 on its test fold and are well calibrated. On the confirmed positives of SaMi-Trop, at the threshold that gives 90 % specificity on PTB-XL, their sensitivity is 10–16 %, and the pooled AUROC of SaMi-Trop against PTB-XL is below 0.5 for every model (0.27–0.38). The label is confounded with the recording format: 2.84 % of the seven-second training records are positive against 0.20 % of the ten-second records, and all SaMi-Trop records are ten seconds long. Among negatives alone, the Chagas score separates seven-second from ten-second records with an AUROC of 0.92–0.96. Training on seven-second records only, which removes the imbalance from the training signal, does not help (sensitivity 12–19 %).

*Confirmed labels.* SaMi-Trop positives against ten-second CODE-15% negatives, the design used in the Challenge, give 0.92–0.97 in distribution for all six models, equally in every age group. But at the threshold of 90 % in-distribution specificity the five models evaluated on PTB-XL call 38–99 % of its 2,198 records positive. The classifier has learned to recognise ten-second CODE-15% recordings; anything else falls on the positive side.

Pretraining does not protect against either shortcut: ECG-FM and ECGFounder keep the most specificity on PTB-XL (0.52–0.62 and 0.34, against 0.01–0.17) and are still unusable. Section 4 suggests what the models read: the baseline offset alone separates ten-second from seven-second CODE-15% records with an AUROC of 0.96, and SaMi-Trop has an intermediate offset. A direct test confirms it for the self-reported labels. The models were trained and tested again with the mean of every lead removed in every crop (Table 10); ECG-FM, which cannot see the offset, was trained on raw input.

**Table 10.** Chagas, self-reported labels: models trained on raw input and with per-crop centring (single runs). Pooled AUROC: SaMi-Trop positives against PTB-XL records. Sensitivity on SaMi-Trop at the threshold with 90 % specificity on PTB-XL.

| Model | CODE-15% test AUROC, raw → centred | Pooled AUROC, raw → centred | Sensitivity, raw → centred |
|---|---|---|---|
| S4 | 0.880 → 0.825 | 0.265 → 0.593 | 0.10 → 0.28 |
| Net-1D | 0.855 → 0.795 | 0.346 → 0.679 | 0.14 → 0.44 |
| ECG-CPC | 0.878 → 0.849 | 0.333 → 0.650 | 0.16 → 0.35 |
| ECGFounder | 0.885 → 0.895 | 0.376 → 0.662 | 0.16 → 0.41 |
| ECG-FM (raw input only) | 0.871 | 0.686 | 0.42 |

With centred input the pooled AUROC moves from below chance to 0.59–0.68 and the sensitivity on confirmed positives from 10–16 % to 28–44 %; ECG-FM reaches the same level without any change to the data. The inverted ranking was produced by the offset: SaMi-Trop records carry 0.5 mV of it, and the models had learned that an offset means a ten-second record and a ten-second record means no Chagas. In distribution the two models trained from scratch lose 0.055–0.060, which brings them to the level that every model reaches within the seven-second records alone (0.78–0.83). What remains is a weak classifier, far below its in-distribution AUROC, and its scores still separate seven- from ten-second negatives (AUROC 0.82–0.92 for four of the five models), so the offset is not the only trace of the export format.

*Confirmed labels with centred input.* The same test for the confirmed-label design gives a partial answer (Table 11). In distribution little changes (0.90–0.95). On PTB-XL the specificity at the in-distribution threshold rises from 0.01–0.34 to 0.21–0.73, and ECG-FM, which is trained on raw input and cannot see the offset, reaches 0.52 and 0.62 in its two runs. No model comes near the 0.90 it has on its own test fold: between a quarter and four fifths of the German recordings are still called positive. The second runs also show how unstable this property is. Net-1D keeps 21 % specificity in one run and 52 % in the other, with in-distribution AUROC 0.953 and 0.903. Removing the offset therefore weakens the shortcut and does not remove it; what else distinguishes the ten-second CODE-15% recordings from everything else, I did not identify.

**Table 11.** Chagas, confirmed labels (SaMi-Trop positives against ten-second CODE-15% negatives): test AUROC, and specificity on PTB-XL at the threshold with 90 % specificity in distribution. Two values are two independent runs.

| Model | Test AUROC, raw | Specificity on PTB-XL, raw | Test AUROC, centred | Specificity on PTB-XL, centred |
|---|---|---|---|---|
| S4 | 0.942 | 0.02 | 0.923, 0.921 | 0.23, 0.31 |
| Net-1D | 0.929 | 0.01 | 0.953, 0.903 | 0.21, 0.52 |
| ECG-CPC | 0.937 | 0.17 | 0.945 | 0.36 |
| ECGFounder | 0.922 | 0.34 | 0.940 | 0.54 |
| ECG-JEPA | 0.950 | – | 0.934, 0.936 | 0.68, 0.73 |
| ECG-FM (raw input only) | 0.965, 0.962 | 0.52, 0.62 | – | – |

# 6 Label efficiency

The paper reports that pretraining improves label efficiency in distribution. Table 12 repeats that measurement for the six shared labels and extends it to transfer.

**Table 12.** Models trained on a random subset of the PTB-XL training records (number of records in brackets), macro-AUROC. Means of two random subsets at 1 % and 5 %, single runs at 10 % and 25 %, three runs at 100 %; ECG-FM one run at 1 % and 5 %, two at 10 % and 25 %.

<!-- table:labeleff -->

![Label efficiency of models trained on a fraction of PTB-XL: in distribution, on the raw CODE-15% fold and on the same fold with aligned input.](../figures/label_efficiency.png){width=100%}

In distribution the advantage of pretraining is large at 1 % of the labels and gone at 5 %. With 174 labelled records ECGFounder reaches 0.948 and ECG-JEPA 0.964, against 0.827 for S4 and 0.855 for Net-1D. From 871 records on, every model is at 0.96 or above. Not every FM is label-efficient: ECG-CPC, pretrained on the same data as ECGFounder but without labels, behaves like a model trained from scratch at 1 % (0.827) and matches ECGFounder from 5 % on. The same holds on Georgia (1 %: ECGFounder 0.925, ECG-JEPA 0.939, others 0.73–0.80). ECG-FM is label-efficient as well (0.943 at 1 %), and on CODE-15%, where alignment makes no difference to it, it scores 0.937–0.963 with reduced labels; its two runs at 25 % give 0.934 and 0.965, a reminder of how far single runs can lie apart under transfer.

The curves on raw CODE-15% input suggest that the advantage of FMs under shift grows as labels become scarce: at 5 % of the labels ECGFounder leads the better from-scratch model by 0.22. Those numbers were measured on the offset. Evaluated on aligned input (third part of Table 12), the same checkpoints give a different picture. At 1 % every model scores on CODE-15% what it scores on PTB-XL (differences between −0.017 and +0.003), and the lead of ECGFounder over the better from-scratch model is 0.090, against 0.093 in distribution. Between 5 % and 25 % a small cost of transfer remains for the models trained from scratch: ECGFounder leads by 0.031, 0.027 and 0.014 at 5, 10 and 25 %, against 0.012, 0.006 and 0.004 in distribution, and by 0.002 with all labels. The label efficiency of the pretrained models therefore carries over to another dataset unchanged, and about nine tenths of its apparent growth under shift was the artefact.

# 7 Discussion

**What pretraining bought in this study.** A large gain with very few labels; a gain of 0.008–0.058 in distribution on datasets of a few thousand records for ECG-CPC, ECGFounder and ECG-JEPA; 0.004–0.010 for ECGFounder and ECG-JEPA when transferring to Georgia; and a lead of 0.015–0.039 for ECG-FM, and for no other pretrained model, on acute coronary syndrome. It did not buy robustness to a change of population, because after alignment the open datasets contain no change of population large enough to hurt any model on these six labels. A model trained from scratch on 17,000 German recordings reads Brazilian, Chinese and American recordings as well as a model pretrained on ten million.

**A benchmark can measure its preprocessing.** The benchmark passes raw amplitudes to the models and filters CODE-15% by record length. Together these two harmless-looking choices turn the CODE-15% column of any cross-dataset comparison into a test of baseline handling, which ranks models by their first layer and their pretraining data. One line of preprocessing, subtracting the mean of each lead in each crop, removes the effect for every model at no cost in distribution. The check that settles the question, evaluating the same weights on transformed input, costs a few GPU-minutes per model. In this project the difference in signal scale was noticed in the first week and the check was run four weeks later; it should come before any interpretation of a transfer result.

**Everything measured downstream of an artefact inherits it.** The calibration loss of ECGFounder, the sex gap of two models and the dependence on the training source were each plausible findings with a plausible explanation, and each was produced by the offset.

**In-distribution metrics cannot certify a model.** The Chagas models have good AUROC, tight confidence intervals, good calibration and no age or sex disparity on their own test fold, and have learned the recording format. Only a test set recorded elsewhere exposed it.

**Limitations.** The six shared labels are rhythm and conduction diagnoses on which all models exceed 0.98 in distribution; labels that depend on fine morphology might show real differences between populations. The aligned results apply a transformation at test time to models trained on raw input; models trained with centred input are evaluated only for Chagas. Most cells outside the headline results are single runs or pairs of runs, and Section 2.5 shows how much a further run can change them. CODE-15% training uses a tenth of the data. Two FMs have seen several target datasets in pretraining.

# 8 Conclusion

The benchmark of Al-Masud et al. reproduces. Extended to transfer between datasets, it at first appears to show that foundation models are robust to distribution shift where supervised models are not. The shift in question is a baseline offset in one export format of one dataset, and a per-record centring step removes both the shift and the difference between models. What remains of the case for ECG foundation models in this study is label efficiency and modest gains on small datasets, which is what the original paper claimed.

# References

1. M. A. Al-Masud, J. M. Lopez Alcaraz, N. Strodthoff. Benchmarking ECG foundational models: a reality check across clinical tasks. ICLR 2026. arXiv:2509.25095.
2. A. Gu, K. Goel, C. Ré. Efficiently modeling long sequences with structured state spaces. ICLR 2022.
3. J. Li et al. An electrocardiogram foundation model built on over 10 million recordings. NEJM AI, 2025.
4. S. Kim. Learning general representation of 12-lead electrocardiogram with a joint-embedding predictive architecture. arXiv:2410.08559, 2024.
5. K. McKeen, S. Masood, A. Toma, B. Rubin, B. Wang. ECG-FM: an open electrocardiogram foundation model. JAMIA Open 8(5), ooaf122, 2025. arXiv:2408.05178.
6. P. Wagner et al. PTB-XL, a large publicly available electrocardiography dataset. Scientific Data 7, 154, 2020.
7. A. H. Ribeiro et al. Automatic diagnosis of the 12-lead ECG using a deep neural network. Nature Communications 11, 1760, 2020.
8. C. S. Cardoso et al. Longitudinal study of patients with chronic Chagas cardiomyopathy in Brazil (SaMi-Trop project). BMJ Open 6, e011181, 2016.
9. H. Liu et al. A large-scale multi-label 12-lead electrocardiogram database with standardized diagnostic statements. Scientific Data 9, 272, 2022.
10. J. Zheng et al. A 12-lead electrocardiogram database for arrhythmia research covering more than 10,000 patients. Scientific Data 7, 48, 2020.
11. M. A. Reyna et al. Will two do? Varying dimensions in electrocardiography: the PhysioNet/Computing in Cardiology Challenge 2021. Computing in Cardiology, 2021.
12. X. Du, Y. Liu, L. Wang, W. He, G. Bin, G. Deng, J. Yang. A large-scale 12-lead electrocardiogram dataset for acute coronary syndrome prediction containing 19,955 ECGs. Scientific Data, 2026. doi:10.1038/s41597-026-07278-0; data: doi:10.6084/m9.figshare.29925314.

# Appendix A. Label mapping

| Label | PTB-XL | CODE-15%, CODE-test | CinC 2021 sources (SNOMED) | Chapman | SPH (AHA code) |
|---|---|---|---|---|---|
| 1AVB | 1AVB | 1dAVb | 270492004 | 1AVB | 82 |
| RBBB | CRBBB | RBBB | 59118001, 713427006 | RBBB | 106 |
| LBBB | CLBBB | LBBB | 164909002 | LBBB | 104 |
| SBRAD | SBRAD | SB | 426177001 | SB | 22 |
| AFIB | AFIB | AF | 164889003 | AFIB | 50 |
| STACH | STACH | ST | 427084000 | ST | 21 |

Only complete bundle branch blocks count, as in the CODE definition.

# Appendix B. Changes to the released code

All changes are applied by `src/patch_upstream.py`, which fails if the upstream lines it expects are not found.

- Additional tasks: the six shared labels for every dataset, Chongqing acute coronary syndrome, three Chagas designs; reduced-label training.
- CPSC2018: the released branch reads a column `labels` that the preprocessing does not write; it now uses the same filtered label column as Georgia and CPSC-Extra (9 classes).
- Ningbo: the number of classes is read from the label file instead of a constant (68 in the released code, which is also what the complete data give).
- ECG-CPC: placeholder data path in the model configuration replaced.
- Macro-AUROC across datasets: labels without positive test records are excluded from the average.
- ECG-FM: wrapper restored from the commented-out upstream code, loaded only when requested; one syntax change for Python 3.9.
- Input transformations for the alignment experiments (`src/input_tfm.py`), applied after resampling and identical for training, validation and test when selected.

# Appendix C. Additional tables

**Table C1.** Controls for the alignment: transformations applied where no mismatch exists (models fine-tuned on PTB-XL).

<!-- table:controls -->

**Table C2.** Confidence intervals, calibration and subgroups of the models fine-tuned on PTB-XL. Intervals are the per-run bounds averaged over runs.

<!-- table:stats -->

![Reliability diagrams of the models fine-tuned on PTB-XL: in distribution, on raw CODE-15% input and on aligned input.](../figures/reliability.png){width=100%}
