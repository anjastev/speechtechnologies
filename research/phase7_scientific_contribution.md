# Proposed title
Speech-Based Emotion Recognition and Stress Estimation: A Comparative Study of Acoustic Features and Pretrained Speech Representations

Scope: pretrained representations are compared for emotion recognition; stress experiments use acoustic features. The title does not imply pretrained stress experiments. Alternative: Comparative Speech Emotion Recognition and Audio-Only Stress Estimation Across Multiple Corpora.

# Problem and objectives
Speech-based affective inference is sensitive to representation, corpus and annotation protocol. This study examines emotion classification, binary observer-rated stress classification and continuous perceived-stress estimation as distinct tasks. Objectives: compare saved acoustic and frozen SSL results; examine pooling and external evaluation; characterize audio-only stress performance; explore associations with emotional dimensions without treating predictions as ground truth.

# Research questions

RQ1: Do saved pretrained SER results exceed acoustic baselines? Descriptively yes: LR macro F1 0.41746 to 0.47416 on RAVDESS and 0.52250 to 0.60206 on CREMA-D; matched splits unconfirmed.

RQ2: How do SSL representations and pooling compare? Saved Wav2Vec2/WavLM comparison 0.601399/0.652096 macro F1; WavLM MLP mean/mean+std 0.68583/0.68936 CV macro F1. No paired significance or verified identical folds.

RQ3: How does external SER perform? TESS Wav2Vec2 LR macro F1 0.386045; internal combined result 0.593625, exact fitted model identity unconfirmed. TESS repeatedly evaluated and has two speakers.

RQ4: What trade-offs characterize binary stress? MAS RF test macro F1 0.638406, stress recall 0.806452, specificity 0.4923 (reconstructed). LR leads CV macro F1; RF test ranking retrospective.

RQ5: Can acoustic models estimate continuous stress? VerBIO RF MAE 0.119801, R2 -0.146809; analytical train-mean baseline RMSE 0.145469 vs RF 0.144474. Weak performance, no clinical validity.

RQ6: Are predicted stress scores associated with VAD? IEMOCAP MAS arousal rho -0.375093; VerBIO -0.051608. Exploratory only, clustering and scale checks outstanding.

RQ7: Does shared multitask learning improve performance? Unanswered; no validated multitask model. Exclude from contribution claims and retain as future work.

# Contributions
1. A descriptive multi-corpus evaluation of acoustic and frozen pretrained representations for speech emotion recognition, including pooling contrasts and external TESS results.
2. An audio-only evaluation of binary and continuous stress targets, highlighting recall/specificity trade-offs and weak continuous regression relative to a constant baseline.
3. An exploratory analysis of associations between transferred stress-model outputs and IEMOCAP affective dimensions, explicitly distinguishing predictions from labels.
4. A documented methodological and quantitative comparison with a scoped literature review, including protocol mismatches and limitations.

These are empirical contributions, not claims of first publication, algorithmic novelty, statistical superiority or clinical validity.

# Limitations and future work
Identical folds and test membership are not established for all representation contrasts. MLP internal early stopping may not be grouped. MAS source-video grouping does not prove speaker independence. Repeated TESS evaluation limits untouched-test status. VerBIO ratings represent perceived stress, not physiological measurements; windows cluster within participants. IEMOCAP has no stress ground truth and scale direction/positive class are not independently revalidated. Literature review is scoped, not systematic; full-text and bibliographic access remain incomplete. No new training, paired significance tests or independent reproduction. Future work: matched group splits, independent external test, participant-level uncertainty, stress SSL embeddings, temporal modeling and masked multitask learning.
