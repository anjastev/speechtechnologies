# Preprocessing

Area: Preprocessing

Our Method: WavLM extraction loads audio and uses 16 kHz processor; other pipelines need individual parameter checks

Literature Ids: P05 P06 P24

Comparison: Frozen SSL approach compatible in principle; preprocessing equivalence not established

Required Action: Record resampling, mono conversion, normalization, silence and duration per pipeline

Local Evidence: src/extract_wavlm_embeddings.py

Excluded Candidate Ids: 

Evidence Limit: Local evidence inherited from Phase 4 audit; no new runtime validation. Literature claims limited to retained source scope.
