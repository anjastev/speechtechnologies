# Phase 4 — Scoped methodological comparison

No retraining. Local evidence is inherited from the archived audit; this revision updates literature scope, not runtime validation.

## Dataset and labels

RAVDESS 1440 speech clips; CREMA-D 7442; combined six classes; TESS 2400 six-class subset; IEMOCAP exploratory; MAS 566 windows; VerBIO 15567 windows

Dataset provenance and annotation constructs differ; windows are not independent participants

Retained references: P01 P02 P03 P04 P09 P34

Limitations / optional follow-up: Document exact label mapping, exclusions and window durations

Local evidence: Phase 1 dataset_inventory.csv; Phase 2 report

## Preprocessing

WavLM extraction loads audio and uses 16 kHz processor; other pipelines need individual parameter checks

Frozen SSL approach compatible in principle; preprocessing equivalence not established

Retained references: P05 P06 P24

Limitations / optional follow-up: Record resampling, mono conversion, normalization, silence and duration per pipeline

Local evidence: src/extract_wavlm_embeddings.py

## Acoustic features

32/105 SER feature experiments; 63 stress features

Custom features are not automatically GeMAPS/eGeMAPS

Retained references: P35

Limitations / optional follow-up: Publish feature definitions and missing-value handling; fit imputation inside folds

Local evidence: Phase 1 feature_audit.csv; Phase 2 reviewed_results.csv

## SSL embeddings

Frozen Wav2Vec2 and WavLM; mean and mean+std pooling; WavLM base 768 per statistic

P24 evaluates attention/correlation pooling on IEMOCAP; ours simpler

Retained references: P05 P06 P08 P24

Limitations / optional follow-up: Check checkpoint IDs, layer choice and identical folds

Local evidence: src/extract_wavlm_embeddings.py; src/compare_wavlm_vs_wav2vec2.py

## Model architecture

LR/SVM/RF/MLP and regression LR/RF

Lightweight downstream models vs deep or multimodal methods

Retained references: P24 P35

Limitations / optional follow-up: Compare matched baselines, not architecture alone

Local evidence: Phase 2 reviewed_results.csv

## Training strategy

Scaler in pipelines; class weighting in selected classifiers; MLP early stopping in some experiments

Internal MLP validation may not respect groups

Retained references: P08 P24

Limitations / optional follow-up: Use group-disjoint validation for tuning and early stopping; freeze test

Local evidence: src/compare_algorithms.py; src/tess/compare_wavlm_classifiers_on_tess.py

## Splitting and validation

GroupShuffleSplit for acoustic comparison; StratifiedGroupKFold for SSL and MAS; GroupKFold for VerBIO

Group unit and evaluation protocol differ across tasks

Retained references: P24 P35

Limitations / optional follow-up: Save exact split IDs, seed, fold membership and model selection rule

Local evidence: src/compare_algorithms.py; src/compare_wavlm_vs_wav2vec2.py; src/mas/phase7/01_compare_three_models.py; src/verbio/13_train_verbio_regression_models.py

## Leakage

Eight identifier checks with zero overlap; two insufficient identifiers

Source-video separation is not speaker separation; no proof of absence of all leakage

Retained references: P35

Limitations / optional follow-up: Check duplicates, speakers, transformations and hyperparameter selection

Local evidence: Phase 1 data_leakage_audit.csv

## Cross-corpus

TESS external evaluation; repeated configurations evaluated

Different label sets and corpus mixtures; TESS two speakers

Retained references: None; local analysis only

Limitations / optional follow-up: Treat TESS selection as exploratory; reserve untouched external corpus

Local evidence: Phase 2 report; src/tess/experiment_wavlm_dataset_balance.py

## Binary stress

MAS audio-only 63 features; 439 train/127 test windows; 107/25 source videos

P09 four signal types and clip-level annotations; target and F1 definition require alignment

Retained references: P09

Limitations / optional follow-up: Verify original label column and clip aggregation; select by grouped CV

Local evidence: Phase 1 split_audit.csv; src/mas/phase7/02_evaluate_models_on_test.py

## Continuous stress

VerBIO fused_mean [0,1]; 9010/6557 windows; 32/20 participants; grouped CV

Perceived stress differs from self-reported anxiety and acted stress

Retained references: P34 P35

Limitations / optional follow-up: DummyRegressor, target shift, participant errors, CCC and window alignment

Local evidence: src/verbio/13_train_verbio_regression_models.py; Phase 1 split_audit.csv

## Emotion-stress relationship

IEMOCAP predicted stress versus VAD Spearman correlations

No stress ground truth; not a stress validation dataset

Retained references: P04

Limitations / optional follow-up: Verify positive class and VAD direction; cluster-aware uncertainty

Local evidence: Phase 2 report

## Strengths and limitations

Multiple tasks, external evaluation, grouped splits and negative findings

Shared features do not establish multi-task benefit or novelty

Retained references: None; local analysis only

Limitations / optional follow-up: Single-task controls and masked losses only if multi-task is implemented

Local evidence: Phase 1 and 2 reports; src/mas/phase7/17_prepare_multitask_data.py

## Conclusion
Separate tasks and evaluation protocols must remain distinct. No claim of universal stress detection or superiority. Additional training is not required to report existing findings; unresolved protocol issues constrain claims.
