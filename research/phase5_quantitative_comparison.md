# Phase 5 — Quantitative comparison

## Evidence and scope
The project metrics are transcribed from Phase 2 reviewed_results.csv (166 rows), not independently rerun. Literature values are inherited from the revised Phase 3 metric table (15 rows). P24 Table 1 and its four-class leave-one-session-out protocol were rechecked against the original PDF in this phase: https://doi.org/10.1109/ICASSP49357.2023.10094673. P09 and P35 retain their earlier source status; no fresh full-text audit is claimed. No external result qualifies for direct ranking under Phase 4 rules.

## SER and pooling
The combined WavLM MLP grouped CV macro F1 is 0.68936. Mean pooling gives 0.68583; mean+std gives 0.68936 (+0.35 percentage points). P24 reports IEMOCAP WavLM UA of 69.44% and 72.56% respectively (+3.12 pp). The direction agrees, but the effect sizes cannot be equated across different corpora, labels and metrics. The saved embedding comparison gives 0.60140 for Wav2Vec2 and 0.65210 for WavLM; identical folds are not established. No significance claim is justified.

## External generalization
TESS macro F1 is 0.38604 for Wav2Vec2 LR and 0.25610 for WavLM LR. These are descriptive external results; model selection using TESS compromises its status as an untouched test. The combined Wav2Vec2 LR internal result is 0.59362, but exact model identity across the internal and external runs is not confirmed; no paired degradation estimate is claimed.

## Binary stress
MAS RF test macro F1 is 0.63841 and stress recall 0.80645. LR has the highest saved CV macro F1 (0.60199), so RF's retrospective test ranking cannot justify selecting it on test data. P09 reports multimodal F1 0.85; averaging and analysis unit differ or remain uncertain. No numeric performance gap is claimed.

## Continuous stress
VerBIO RF test MAE 0.11980 versus LR 0.12573 (4.71% relative reduction); RF R2 remains negative (-0.14681), indicating worse squared error than the test-target mean reference. P35 reports StressDat R2 0.72 and CCC 0.83 on acted speech; this is contextual, not a matched benchmark. CCC is not available for the project.

## Exploratory transfer
IEMOCAP MAS predicted stress versus arousal Spearman rho is -0.37509. VerBIO predicted stress versus arousal is -0.05161. These are associations of model outputs, not validated stress measures; speaker/session clustering and domain shift remain limitations.

## Conclusion
The evidence supports descriptive comparisons of representations, pooling and generalization, and documents the difficulty of audio-only stress estimation. It does not establish superiority over published systems or statistical significance. Phase 6 can focus on existing predictions, protocol checks and error analysis without retraining, subject to availability of saved predictions.
