# Research questions

RQ1: Do saved pretrained SER results exceed acoustic baselines? Descriptively yes: LR macro F1 0.41746 to 0.47416 on RAVDESS and 0.52250 to 0.60206 on CREMA-D; matched splits unconfirmed.

RQ2: How do SSL representations and pooling compare? Saved Wav2Vec2/WavLM comparison 0.601399/0.652096 macro F1; WavLM MLP mean/mean+std 0.68583/0.68936 CV macro F1. No paired significance or verified identical folds.

RQ3: How does external SER perform? TESS Wav2Vec2 LR macro F1 0.386045; internal combined result 0.593625, exact fitted model identity unconfirmed. TESS repeatedly evaluated and has two speakers.

RQ4: What trade-offs characterize binary stress? MAS RF test macro F1 0.638406, stress recall 0.806452, specificity 0.4923 (reconstructed). LR leads CV macro F1; RF test ranking retrospective.

RQ5: Can acoustic models estimate continuous stress? VerBIO RF MAE 0.119801, R2 -0.146809; analytical train-mean baseline RMSE 0.145469 vs RF 0.144474. Weak performance, no clinical validity.

RQ6: Are predicted stress scores associated with VAD? IEMOCAP MAS arousal rho -0.375093; VerBIO -0.051608. Exploratory only, clustering and scale checks outstanding.

RQ7: Does shared multitask learning improve performance? Unanswered; no validated multitask model. Exclude from contribution claims and retain as future work.
