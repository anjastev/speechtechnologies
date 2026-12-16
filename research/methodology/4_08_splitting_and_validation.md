# Splitting and validation

Area: Splitting and validation

Our Method: GroupShuffleSplit for acoustic comparison; StratifiedGroupKFold for SSL and MAS; GroupKFold for VerBIO

Literature Ids: P24 P35

Comparison: Group unit and evaluation protocol differ across tasks

Required Action: Save exact split IDs, seed, fold membership and model selection rule

Local Evidence: src/compare_algorithms.py; src/compare_wavlm_vs_wav2vec2.py; src/mas/phase7/01_compare_three_models.py; src/verbio/13_train_verbio_regression_models.py

Excluded Candidate Ids: P13 P32 P37

Evidence Limit: Local evidence inherited from Phase 4 audit; no new runtime validation. Literature claims limited to retained source scope.
