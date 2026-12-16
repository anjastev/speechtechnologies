# Training strategy

Area: Training strategy

Our Method: Scaler in pipelines; class weighting in selected classifiers; MLP early stopping in some experiments

Literature Ids: P08 P24

Comparison: Internal MLP validation may not respect groups

Required Action: Use group-disjoint validation for tuning and early stopping; freeze test

Local Evidence: src/compare_algorithms.py; src/tess/compare_wavlm_classifiers_on_tess.py

Excluded Candidate Ids: P41

Evidence Limit: Local evidence inherited from Phase 4 audit; no new runtime validation. Literature claims limited to retained source scope.
