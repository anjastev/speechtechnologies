# Binary stress

Area: Binary stress

Our Method: MAS audio-only 63 features; 439 train/127 test windows; 107/25 source videos

Literature Ids: P09

Comparison: P09 four signal types and clip-level annotations; target and F1 definition require alignment

Required Action: Verify original label column and clip aggregation; select by grouped CV

Local Evidence: Phase 1 split_audit.csv; src/mas/phase7/02_evaluate_models_on_test.py

Excluded Candidate Ids: P29 P30 P31 P32

Evidence Limit: Local evidence inherited from Phase 4 audit; no new runtime validation. Literature claims limited to retained source scope.
