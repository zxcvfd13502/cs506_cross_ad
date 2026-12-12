# CROSS-AD: Learning from Unpaired EEG and MRI for Alzheimer's Disease Classification

**Runkun Guo and Aoming Liu**  
Boston University · CS 506: Tools for Data Science · Fall 2026

**Final presentation:** https://www.youtube.com/watch?v=-ttT4ZuS_nU.

## Quick start and reproducibility

The pipeline separates data acquisition, feature extraction, model training, interpretation, and report generation. It is supported on Linux (tested on Ubuntu in GitHub Actions and on the BU SCC) with Python 3.10; the experiments were run on the Boston University Shared Computing Cluster (BU SCC). FreeSurfer with `mri_synthseg` and the AWS CLI are needed for the raw-data pipeline; a GPU is used for the CNN experiments.

BrainLat is not public, so no participant-level data (raw or derived) is in this repository. What is committed is enough to check every reported number without data access: the aggregate cross-validation outputs in `results/`, and the trained parameters of the two final models in `models/crossad_final.json` (plain JSON: encoder weights, fusion weights and pool-level normalization statistics; no participant rows or IDs). From the repository root:

```bash
make install      # Create .venv and install requirements.txt
make test         # Unit tests on synthetic data + checks that README numbers match results/
make reproduce    # Rebuild Tables 1-2, headline numbers and result figures from results/,
                  # then load the released model and check it reproduces its exported predictions
```

`make reproduce` writes `results/final/table1_main_results.csv`, `table2_ablations.csv`, `headline_numbers.json`, `tables.md`, and regenerated result figures in `reports/final/generated/`. To score new participants with the released model, prepare a CSV with a `site` column (`AR`, `CL` or `GR`) and the 26 EEG and 16 MRI features listed in the model file (Section 3.4), then run `make predict IN=features.csv OUT=predictions.csv`.

For full reproduction from raw data, obtain authorized BrainLat access, configure the Synapse token locally, install the external tools, and edit `data.root` and `paths.work` in `configs/*.yaml`. Never commit credentials or restricted participant-level data.

```bash
make data         # Acquire and verify BrainLat and OpenNeuro
make features     # Audit pairs; clean EEG; extract MRI and EEG features
make train        # Train baselines, fusion models and ablations
make interpret    # Error analysis and biomarker comparisons
make export-models  # Retrain the two final models on all data -> models/crossad_final.json
make report       # Generate final reports and tables
```

`make all` runs the complete pipeline. On a machine without a GPU, add `DEVICE=cpu`; on the BU SCC, `make PY=python <target>` uses the loaded `python3/3.10.12` and `pytorch/1.13.1` modules instead of `.venv`. The supported environment includes NumPy 1.24, pandas 2.0, SciPy 1.11, scikit-learn 1.3, statsmodels 0.14, PyTorch 1.13, MNE 1.6, Synapse client, PyYAML and Matplotlib. The BU SCC jobs are in `jobs/`. See [Appendix A](#appendix-a-implementation-and-repository-layout) for details.

## Abstract

Multimodal learning for Alzheimer's disease (AD) is constrained by the limited availability of participants with both structural MRI and resting-state electroencephalography (EEG). We introduce CROSS-AD, a pretrain-then-fuse framework that learns modality-specific representations from larger single-modality pools and fits a low-capacity fusion classifier on paired observations. Using 404 MRI scans and a candidate pool of 137 EEG recordings across three sites, we evaluate the framework on 25 paired BrainLat participants (15 AD, 10 cognitively normal). Under repeated five-fold cross-validation with held-out participants excluded from pretraining, the best-performing fusion configuration achieves macro-F1 of 0.908 and ROC AUC of 0.970, compared with 0.784 and 0.849 for the pretrained MRI baseline. Ablations indicate that pool pretraining, cross-site EEG harmonization, and compact spectral representations contribute to performance. A seven-marker variant without paired fitting achieves macro-F1 of 0.913. These findings motivate further evaluation of unpaired-data pretraining for low-sample multimodal classification. Because the final configuration was selected using the same paired cohort, the reported performance is exploratory and requires independent validation.

<p align="center"><img src="reports/final/figures/architecture.png" alt="Two-stage CROSS-AD architecture with independent MRI and EEG encoders and a frozen-feature fusion head" width="100%"></p>

**Figure 1.** CROSS-AD architecture. Modality-specific encoders are trained on single-modality pools, then frozen. A 17-parameter logistic regression combines their representations using paired training participants.

## 1. Introduction

Structural MRI and resting-state EEG provide complementary views of neurodegeneration. MRI captures regional atrophy and ventricular enlargement [2], whereas EEG measures changes in neural activity, including altered spectral power [3, 4]. Combining these modalities may improve classification, but acquiring both measurements from the same participant is costly and paired datasets remain limited. Larger collections of single-modality observations are considerably easier to obtain.

We study whether unimodal pretraining can support effective multimodal classification when only a small paired training cohort is available. Rather than imputing missing modalities or constructing artificial EEG–MRI pairs, CROSS-AD learns the two representations independently and combines them only when genuinely matched measurements are available.

Our contributions are:

1. A two-stage fusion framework that transfers modality-specific representations to a low-capacity classifier, limiting the number of parameters optimized in the paired stage.
2. A participant-level evaluation of nine classification methods and ten ablations on shared cross-validation folds, including comparisons of pretraining, harmonization and representation choices.
3. A cross-site EEG preprocessing pipeline and an aggregate analysis of biomarker effects, model attribution and complementary classification errors.

The task is binary AD-versus-cognitively-normal (CN) classification. The study is a retrospective research benchmark, not a clinical diagnostic system.

## 2. Related work

Multimodal machine learning commonly combines representations using early, intermediate or late fusion [5]. Missing-modality approaches such as SMIL [6] address incomplete inputs through learned cross-modal mechanisms. Our setting differs: we have separate, comparatively large unimodal pools but very few matched observations. We therefore avoid learning a cross-modal reconstruction model.

For EEG, interpretable spectral features reflect slowing associated with AD [3, 4], while the aperiodic spectrum and weighted phase-lag index provide additional candidate features [8, 9]. Compact neural encoders such as EEGNet [10] and contrastive representation learning [11] offer alternatives to feature-based models. For MRI, SynthSeg supports automated regional segmentation across heterogeneous acquisitions [7]. We compare these design choices under the same paired evaluation protocol rather than assuming that more expressive models will generalize better.

## 3. Data and preprocessing

### 3.1 Data collection and cohort construction

BrainLat [12] contains cross-sectional neuroimaging from Argentina, Chile, Colombia, Mexico and Peru. Its diagnosis table contains 761 participants, including 270 AD and 245 CN. We use T1-weighted structural MRI and resting-state EEG. The MRI pool spans eight acquisition sites; the BrainLat EEG pool originates from Argentina and Chile.

OpenNeuro ds004504 [13] contributes clinical resting-state EEG from Greece: 36 AD, 29 CN and 23 frontotemporal dementia (FTD) participants. Only AD/CN recordings are used for supervised classification; additional diagnoses are included in the self-supervised experiment. ADNI was used in the October prototype but is not part of the final fusion model.

| Data source | Acquisition and access | Role |
|---|---|---|
| [BrainLat](https://doi.org/10.7303/syn51549340) | Synapse API, approximately 105 GB; resumable downloads and checksum verification | MRI pool, EEG pool, paired cohort |
| [OpenNeuro ds004504](https://openneuro.org/datasets/ds004504) | Public BIDS EEG, S3 synchronization and verification | Additional EEG site |
| [ADNI](https://ida.loni.usc.edu/) | Authorized FreeSurfer regional-measure exports | Earlier unimodal prototype only |

Pairs are identified exclusively through the documented MRI-to-EEG identifier mapping. We do not pair different participants across datasets. From the 515 AD/CN entries in BrainLat, 73 have documented EEG IDs; requiring a released MRI, usable T1 volume and EEG signal leaves 25 paired participants. The documented selection sequence is 515 AD/CN entries, 73 linked EEG IDs, 42 released MRI records, 28 usable T1 scans, and 25 usable paired records. These counts come from the audit output (`results/paired/audit_counts.csv`) and match Figure 2B.

| Cohort | AD | CN | Other | Total |
|---|---:|---:|---:|---:|
| MRI candidate pool | 227 | 177 | — | 404 |
| BrainLat EEG candidate pool | 35 | 37 | — | 72 |
| OpenNeuro labeled EEG pool | 36 | 29 | — | 65 |
| Combined labeled EEG candidate pool | 71 | 66 | — | 137 |
| Self-supervised EEG pool | 56 | 56 | 81 | 193 |
| Paired evaluation cohort | 15 | 10 | — | 25 |

Candidate pool totals are before outer-fold exclusions. They are not counts of disjoint participants across all rows. The self-supervised pool comprises FTD (42), multiple sclerosis (23) and Parkinson's disease (16) in addition to AD/CN; paired participants are excluded from that experiment as reported.

<p align="center"><img src="reports/final/figures/cohort_audit.png" alt="Cohort counts by site and diagnosis and paired-cohort selection audit" width="100%"></p>

**Figure 2.** Cohort composition and paired-data availability. The MRI site counts shown are before removal of the duplicate scan (405 rather than 404). The final paired evaluation is restricted to one Chilean acquisition site.

### 3.2 Data characteristics and potential confounding

| Cohort | AD / CN | Mean age (SD), AD | Mean age (SD), CN | Age comparison |
|---|---:|---:|---:|---:|
| Paired cohort | 15 / 10 | 77.6 (9.2) | 74.4 (3.0) | p = 0.23 |
| BrainLat MRI, before duplicate removal | 227 / 178 | 73.0 (8.2) | 67.9 (8.9) | p < 0.001 |
| BrainLat EEG, historical subset* | 35 / 32 | 76.5 (7.6) | 69.8 (7.7) | p = 0.002 |
| OpenNeuro EEG | 36 / 29 | 66.4 (7.9) | 67.9 (5.4) | p = 0.38 |

*The BrainLat EEG demographic values come from the earlier data report, not the final 72-recording pool. Age is missing for 20 CN participants in the MRI demographic summary. The paired groups also differ in education (10.5 vs. 13.6 years, p = 0.08); the sex comparison gives p = 0.44.*

The EEG sources use different acquisition systems: BrainLat uses 128-channel BioSemi recordings at 512 Hz, while ds004504 uses a 19-channel montage at 500 Hz. Recording duration and protocol also vary. All BrainLat AD recordings are labeled rs-HEP, whereas most CN recordings are labeled rs; five paired CN recordings are rs-HEP. Several MRI sites contribute only one diagnostic group. These associations create substantial risk of site and protocol confounding. Evaluating within one paired site and excluding site as a predictor reduce some sources of bias, but cannot establish that confounding has been eliminated.

### 3.3 Cleaning and harmonization

| Issue | Processing decision |
|---|---|
| EEG artifacts | Reject bad channels and epochs using peak-to-peak amplitude exceeding max(150 µV, median + 4 MAD); require at least 30 clean epochs. |
| Variable recording length | Average reference, band-pass at 1–30 Hz, resample to 256 Hz, cap at 300 s, segment into 2-s epochs and take median features across clean epochs. |
| Cross-site EEG differences | Map BrainLat to the 19-channel OpenNeuro montage using inverse-angle interpolation from the three nearest good electrodes; re-reference and standardize by site using pool training rows. |
| MRI variability | Use `mri_synthseg --parc --robust`; normalize structural volumes by intracranial volume (ICV); flag automated QC scores below 0.65. |
| Missingness | Exclude unusable recordings and scans or undocumented pairs; remove nine unusable or duplicate Chilean control EEG recordings; fit median imputation only on training data. |
| Duplicate observations | Exclude candidate EEG duplicates identified using recording metadata and one voxel-identical MRI scan with an alternative ID. Exclude held-out paired identities from pretraining. |

All 137 candidate AD/CN EEG recordings in the final labeled pool passed the stated quality criterion. BrainLat recordings retained a median of 150 clean epochs. All fitted imputation and scaling statistics are estimated without the held-out participants, according to the reported protocol.

### 3.4 Feature extraction

The main EEG representation consists of 26 features: relative delta, theta, alpha and beta power and the theta/alpha ratio in frontal, central, temporal, posterior and global regions, plus peak alpha frequency. The extended 40-feature representation adds the 1/f exponent, spectral entropy and global weighted phase-lag index.

The MRI representation consists of 16 ICV-normalized bilateral regional volumes: hippocampus, amygdala, entorhinal, parahippocampal, fusiform, inferior/middle temporal, temporal pole, precuneus, isthmus/posterior cingulate, inferior parietal, lateral/inferior-lateral ventricles, cerebral cortex and white matter. Left and right measurements are summed where applicable.

These compact feature sets are motivated by established AD markers and the limited paired sample size. Exploratory summaries suggest higher theta/alpha ratios and lower peak alpha frequencies in AD. Cross-site pooled biomarker effects are presented in Section 6.4.

## 4. Method

### 4.1 Modality-specific pretraining

Let $m\in\{E,M\}$ index EEG and MRI, and let $\mathcal{D}_m$ be the corresponding labeled candidate pool. In an outer fold, remove all held-out participant records from both pools. We learn an eight-dimensional encoder from each remaining pool:

$$
f_m:\mathbb{R}^{d_m}\rightarrow\mathbb{R}^{8},
\qquad d_E=26,\quad d_M=16.
$$

The encoder architecture is Linear(16 hidden units), ReLU, Dropout(0.3), Linear(8 output units), ReLU. A linear classification head is trained jointly with the encoder using class-balanced cross-entropy. Training uses AdamW (learning rate 0.003, 300 full-batch epochs); weight decay is selected from 0.001, 0.01 and 0.1 on a stratified 20% pool validation split before refitting on the eligible pool. The pretrained encoder is then frozen.

### 4.2 Low-capacity paired fusion

For paired participant $i$, concatenate the two frozen representations:

$$
z_i=[f_E(x_i^E);f_M(x_i^M)]\in\mathbb{R}^{16},
\qquad \hat p_i=\sigma(w^\top z_i+b).
$$

A class-balanced L2-regularized logistic regression head is trained on the outer training fold. The inverse regularization strength $C$ is selected from 0.01, 0.1 and 1 using three inner folds. The fusion stage fits 16 weights and one intercept. This choice reduces the parameter burden relative to an end-to-end paired network; it does not imply that paired labels are unused during pool pretraining when eligible training participants also appear in a pool.

### 4.3 Seven-marker variant

As an interpretable alternative, we use three MRI markers (hippocampus, entorhinal cortex and lateral ventricles) and four EEG markers (temporal/posterior theta/alpha, posterior alpha and peak alpha frequency). Separate L2 logistic models are trained on the eligible modality pools; their log-odds are summed for paired prediction. No additional fusion head is fitted on paired labels. This score-combination rule is a simple comparator, not a guarantee of calibrated posterior probabilities.

## 5. Experimental setup

**Evaluation.** Ten repeats of five-fold stratified participant-group cross-validation (seed 2026) are used on the same 25 participants. All methods share the outer folds. Macro-F1 is the primary performance metric; ROC AUC is secondary. Reported intervals use 2,000 participant-level bootstrap resamples of paired predictions. Standard deviations summarize variation across repeats, not independent estimates of population uncertainty.

**Baselines.** Demographics-only logistic regression; pretrained MRI-only encoder; EEG-only CNN ensemble; paired-only MLP fusion; linear feature fusion; score-level fusion; and CNN-embedding fusion. The EEG-only stream ablation is distinct from the standalone CNN baseline.

**Ablation design.** The 24 configurations combine two EEG pool choices, three harmonization options, two feature sets, and two encoder types. Additional CNN and self-supervised experiments use an EEGNet-style encoder and contrastive NT-Xent loss (temperature 0.1) on 193 recordings. Model selection across the 24 configurations uses the same paired evaluation cohort; therefore the selected configuration's cross-validation results are exploratory rather than a fully nested, unbiased estimate.

**Implementation.** Experiments were conducted with Python 3.10, scikit-learn, PyTorch, MNE [14] and FreeSurfer. The reported feature grid takes about 11 minutes on eight CPU cores, and CNN ensembles take about 6–8 minutes on a GPU.

## 6. Results

### 6.1 Comparison with unimodal and fusion baselines

| Method | Input | Macro-F1 ↑ | ROC AUC ↑ |
|---|---|---:|---:|
| Demographics only | Age + sex | 0.475 | 0.493 |
| MRI only (pretrained encoder + LR) | MRI | 0.784 | 0.849 |
| EEG only (raw EEG CNN) | EEG | 0.756 | 0.860 |
| Early fusion (paired-only MLP) | EEG + MRI | 0.777 | 0.862 |
| Linear feature fusion | EEG + MRI | 0.803 | 0.883 |
| Score-level fusion | EEG + MRI | 0.799 | 0.893 |
| CNN-embedding fusion | EEG + MRI | 0.816 | 0.913 |
| CROSS-AD (selected pretrain-then-fuse) | EEG + MRI | 0.908 ± 0.026 | **0.970** |
| CROSS-AD (seven-marker variant) | EEG + MRI | **0.913 ± 0.023** | 0.937 |

**Table 1.** Mean performance on the 25 paired participants across 10 × 5-fold CV. The ± values, where reported, are SDs across repeats. MRI has the higher macro-F1 among unimodal baselines; the EEG CNN has the higher AUC.

<p align="center"><img src="reports/final/figures/model_comparison.png" alt="Macro-F1 comparison across nine models" width="90%"></p>

**Figure 3.** Macro-F1 across baseline and proposed methods. The selected CROSS-AD configuration is the best among 24 evaluated variants.

Compared with the pretrained MRI baseline, selected CROSS-AD improves macro-F1 by 0.124 (95% bootstrap CI: 0.005 to 0.255); 98% of bootstrap resamples favor fusion. This nominal interval does not account for selection over configurations and should not be interpreted as confirmatory evidence. The gain over the earlier BrainLat-only approach is 0.068 (CI: −0.002 to 0.148).

The seven-marker model achieves a higher mean macro-F1 but lower AUC than the selected learned fusion model. Relative to its own MRI baseline (0.838), the marker-based fusion gain is 0.075 (CI: −0.012 to 0.194). This comparison is compatible with both no gain and substantial benefit. The earlier BrainLat-only model (0.840 macro-F1, 0.905 AUC) is distinct from the selected external-EEG configuration. Probability-based metrics for the earlier model should not be attributed to this final configuration.

### 6.2 Ablation study

| Variant | Macro-F1 | ROC AUC | Δ F1 vs. full |
|---|---:|---:|---:|
| Selected CROSS-AD | 0.908 | 0.970 | — |
| Without EEG stream | 0.784 | 0.849 | −0.124 |
| Without MRI stream | 0.728 | 0.768 | −0.180 |
| Without pool pretraining (paired MLP) | 0.777 | 0.862 | −0.131 |
| Without external EEG site | 0.869 | 0.948 | −0.039 |
| BrainLat-only, native montage | 0.840 | 0.905 | −0.068 |
| Without per-site normalization | 0.873 | 0.951 | −0.035 |
| Extended EEG features (+14) | 0.800 | 0.882 | −0.108 |
| Linear EEG encoder (1-D score) | 0.799 | 0.893 | −0.109 |
| CNN EEG encoder | 0.816 | 0.913 | −0.092 |
| CNN + contrastive SSL | 0.814 | 0.910 | −0.094 |

**Table 2.** Ablation results relative to the selected configuration.

Pool pretraining is associated with a substantial performance increase relative to paired-only training. External EEG and per-site normalization are associated with smaller gains. Expanded features and raw-signal CNN encoders did not improve mean performance in this setting. Across the grid, eight-dimensional EEG representations averaged macro-F1 of 0.847, compared with 0.802 for score-level representations. These comparisons suggest that compact representations can be useful when paired data are scarce, but do not isolate causal effects of architectural choices.

### 6.3 Evidence Consistent with EEG–MRI Complementarity

<p align="center"><img src="reports/final/figures/error_analysis.png" alt="Aggregate comparison of corrected and newly introduced MRI classification errors" width="85%"></p>

**Figure 4.** Mean MRI errors corrected and new errors introduced by fusion across CV repeats. The pretrained MRI baseline makes 5.3 errors per repeat.

Selected CROSS-AD corrects an average of 4.0 MRI errors while introducing 0.9 new errors per repeat. The error analysis suggests that functional EEG features can help when structural markers are less informative. Conversely, adding EEG can also worsen prediction for participants whose structural and functional evidence disagree.

In the paired cohort, a regression using hippocampal, entorhinal and ventricular volumes plus age explains 7–14% of the variance of the examined EEG markers. The standardized group difference of the EEG composite remains after residualization (Cohen's d = 0.88 before, 0.99 after). These descriptive findings support the plausibility of complementary information but neither establish conditional independence nor rule out confounding.

### 6.4 Biomarker interpretation and cross-site consistency

<p align="center"><img src="reports/final/figures/biomarker_effects.png" alt="Pooled standardized AD versus CN differences for six MRI and EEG biomarkers" width="85%"></p>

**Figure 5.** Pooled AD–CN Cohen's d for six pre-specified markers, based on the reported random-effects meta-analysis [15]. MRI estimates are age-adjusted. Positive values indicate larger measurements in AD.

Of 49 features with a pre-established expected direction, 45 follow that direction and 35 have nominal intervals excluding zero. The pooled effects include temporal theta/alpha (d = 1.00), posterior alpha (d = −0.73), and hippocampal volume (d = −1.17). Integrated gradients [16] assign 53% of reported attribution to EEG features; hippocampal volume has the largest individual attribution (9.6%). Attribution is model-dependent and does not establish biological causation. Cross-site marker summaries are not independent external validation of the paired classifier.

## 7. Limitations and future work

- **Model-selection bias:** the final configuration is chosen from 24 variants scored on the same paired cohort. The pre-specified main configuration achieved 0.799 macro-F1. The 0.908 result and its nominal bootstrap interval are therefore not an independent test-set estimate.
- **Sample size and generalization:** only 25 participants from one Chilean site have paired data. Repeated CV does not create independent participants [17]. Unpaired pool size does not substitute for an independent paired test cohort.
- **Protocol and site confounding:** EEG acquisition protocol is associated with diagnosis, and MRI site composition is imbalanced. Harmonization and a single-site comparison do not remove all residual confounding.
- **Measurement and model limitations:** interpolating 128 channels to 19 loses spatial detail; entorhinal volume and peak alpha frequency exhibit substantial cross-site heterogeneity (I² = 90% and 72%). Model attribution and probability calibration need independent assessment.
- **Clinical scope:** the study compares diagnosed AD and CN only; it does not evaluate MCI, differential diagnosis, prospective screening, or clinical deployment.

Future work should move configuration selection inside the training folds, evaluate multiple encoder seeds, measure probability-based performance (log-loss and Brier score) for the final configuration, and validate on an independent paired cohort. Stronger cross-site and protocol-matched evaluation is especially important.

## 8. Conclusion

CROSS-AD addresses paired-data scarcity by transferring compact EEG and MRI representations learned from separate unimodal pools. The selected fusion configuration achieves a macro-F1 of 0.908 and an AUC of 0.970, outperforming the evaluated unimodal and conventional fusion baselines. The seven-marker variant offers a promising transparent alternative. Ablation studies, error analysis, and structure–function associations provide evidence consistent with complementary information from EEG and MRI. However, the small paired cohort (n = 25), potential site-related confounding, and the association between EEG acquisition protocols (rs versus rs-HEP) and diagnostic labels prevent us from attributing the observed improvements exclusively to complementary disease-related information. These exploratory findings require validation on larger, independent, protocol-matched cohorts with model selection confined to training data.

## Appendix A. Implementation and repository layout

Every Makefile target maps onto modules of the `crossad` package:

| Target | Main modules or operation |
|---|---|
| `data` | `crossad.data.fetch_brainlat_all`; OpenNeuro S3 sync and verification |
| `features` | `crossad.paired.paired_audit`, `paired_eeg_features`, `paired_mri_features`, `crossad.pretrain.pretrain_cohorts`, `crossad.eegv2.prepare` |
| `train` | `crossad.paired.paired_train`, `crossad.pretrain.pretrain_train`, `crossad.eegv2.features_train`, `crossad.eegv2.cnn` |
| `interpret` | `crossad.eegv2.complementarity`, `crossad.eegv2.interpret` |
| `export-models` | `crossad.final.export_models`: final models trained on all pools and all 25 pairs |
| `report` | Aggregate-result report generators under `crossad/reports/`; `crossad.final.tables` |
| `reproduce` | `crossad.final.tables`, `crossad.final.predict --example` (no data access needed) |
| `predict` | `crossad.final.predict` on a user-supplied feature CSV |

### Testing and CI

`make test` runs pytest on synthetic data: participant separation across splits, exclusion of held-out participants from pretraining pools, tensor shapes, spectral feature extraction on synthetic signals, a pipeline smoke test, and reproducibility checks (README Tables 1-2 and headline numbers recomputed from `results/`; the released model in `models/` reproduces the probabilities recorded when it was exported, handles missing values and rejects unknown sites). The GitHub workflow `.github/workflows/tests.yml` runs `make install` and `make test` with Python 3.10 on Ubuntu for every push and pull request. With authorized data, `python -m tests.paired_smoke_test` is an additional end-to-end check.

**Released model.** `models/crossad_final.json` holds the selected CROSS-AD model (EEG variant `all|site_z|bp26|mlp`, MRI encoder and 17-parameter fusion head) and the seven-marker variant, retrained on all pool recordings and all 25 paired participants with seed 2026. It is meant for reuse and inspection; the cross-validated numbers in Section 6 come from the per-fold models, not from this file. Its in-sample fit on the 25 training pairs is recorded in the file and is not a performance estimate.

### Repository organization (final release)

```text
Makefile                      # install, test, reproduce, data, train and reporting targets
requirements.txt              # Python dependencies
.github/workflows/tests.yml   # automated tests
configs/                      # data paths, seeds and experiment settings
crossad/                      # data, preprocess, paired, pretrain, eegv2, final, reports
models/                       # released parameters of the final models (JSON)
jobs/                         # BU SCC batch scripts
tests/                        # synthetic tests and data-dependent smoke tests
results/                      # permitted aggregate metrics; results/final = README tables
reports/final/figures/        # aggregate figures used in this README
reports/final/generated/      # result figures regenerated by `make reproduce`
docs/                         # data-sharing manifest
processed/                    # shareable OpenNeuro derivatives
```

To contribute, create a branch, run `make test` before opening a pull request, update configuration rather than hardcoding paths, reuse participant-level splits, run tests and keep restricted data outside the repository. BrainLat and ADNI require authorized access; no raw or restricted derived participant-level files should be committed. Consult the data-sharing manifest and applicable terms before uploading plots, reports or data.

## Appendix B. Project development

| Milestone | Implementation | Reported results |
|---|---|---|
| October | Unpaired ADNI MRI and EEG prototypes, modeled separately | MRI AUC 0.91; EEG AUC 0.65–0.80 |
| November | Identified 25 documented BrainLat pairs; paired models and first pretraining pipeline | Paired MLP macro-F1 0.777; BrainLat-only fusion 0.840 |
| Final | External EEG site, common montage, harmonization, grid search and interpretation | Selected fusion macro-F1 0.908 / AUC 0.970; seven-marker F1 0.913 |

## References

1.  World Health Organization. *Dementia* fact sheet (2023).
2.  Frisoni G.B., Fox N.C., Jack C.R., Scheltens P., Thompson P.M. The
    clinical use of structural MRI in Alzheimer disease. *Nat.
    Rev. Neurol.* 6, 67–77 (2010).
3.  Jeong J. EEG dynamics in patients with Alzheimer’s disease. *Clin.
    Neurophysiol.* 115, 1490–1505 (2004).
4.  Babiloni C. et al. What electrophysiology tells us about Alzheimer’s
    disease: a window into the synchronization and connectivity of brain
    neurons. *Neurobiol. Aging* 85, 58–73 (2020).
5.  Baltrušaitis T., Ahuja C., Morency L.-P. Multimodal machine
    learning: a survey and taxonomy. *IEEE TPAMI* 41(2), 423–443 (2019).
6.  Ma M. et al. SMIL: Multimodal learning with severely missing
    modality. *AAAI* (2021).
7.  Billot B. et al. Robust machine learning segmentation for
    large-scale analysis of heterogeneous clinical brain MRI datasets.
    *PNAS* 120(9), e2216399120 (2023).
8.  Donoghue T. et al. Parameterizing neural power spectra into periodic
    and aperiodic components. *Nat. Neurosci.* 23, 1655–1665 (2020).
9.  Vinck M. et al. An improved index of phase-synchronization for
    electrophysiological data in the presence of volume-conduction,
    noise and sample-size bias. *NeuroImage* 55, 1548–1565 (2011).
10. Lawhern V.J. et al. EEGNet: a compact convolutional neural network
    for EEG-based brain–computer interfaces. *J. Neural Eng.* 15, 056013
    (2018).
11. Chen T., Kornblith S., Norouzi M., Hinton G. A simple framework for
    contrastive learning of visual representations. *ICML* (2020).
12. Prado P. et al. The BrainLat project, a multimodal neuroimaging
    dataset of neurodegeneration from underrepresented backgrounds.
    *Sci. Data* 10, 889 (2023).
13. Miltiadous A. et al. A dataset of scalp EEG recordings of
    Alzheimer’s disease, frontotemporal dementia and healthy subjects
    from routine EEG. *Data* 8(6), 95 (2023).
14. Gramfort A. et al. MEG and EEG data analysis with MNE-Python.
    *Front. Neurosci.* 7, 267 (2013).
15. DerSimonian R., Laird N. Meta-analysis in clinical trials. *Control.
    Clin. Trials* 7, 177–188 (1986).
16. Sundararajan M., Taly A., Yan Q. Axiomatic attribution for deep
    networks. *ICML* (2017).
17. Varoquaux G. Cross-validation failure: small sample sizes lead to
    large error bars. *NeuroImage* 180, 68–77 (2018).

## AI Usage Declaration

Generative AI tools (ChatGPT and Claude) were used to assist with code development, debugging, documentation, and manuscript editing. The authors take full responsibility for the methodology, experimental results, interpretations, and final content of this project.


## Acknowledgments

Data used in the October prototype were obtained from the Alzheimer’s
Disease Neuroimaging Initiative (ADNI) database (adni.loni.usc.edu).
Data collection and sharing for ADNI was funded by the National
Institutes of Health (Grant U01 AG024904) and DOD ADNI (Department of
Defense award number W81XWH-12-2-0012). As such, the investigators
within the ADNI contributed to the design and implementation of ADNI
and/or provided data but did not participate in analysis or writing of
this work. A complete listing of ADNI investigators can be found at
http://adni.loni.usc.edu/wp-content/uploads/how_to_apply/ADNI_Acknowledgement_List.pdf.
We thank the BrainLat consortium and the ds004504 authors for sharing
their data, and Boston University Research Computing for the Shared
Computing Cluster.

**Contact:** Aoming Liu (amliu@bu.edu) ; Runkun Guo (stsun@bu.edu)
