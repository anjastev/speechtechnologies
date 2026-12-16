# SSL embeddings

Area: SSL embeddings

Our Method: Frozen Wav2Vec2 and WavLM; mean and mean+std pooling; WavLM base 768 per statistic

Literature Ids: P05 P06 P08 P24

Comparison: P24 evaluates attention/correlation pooling on IEMOCAP; ours simpler

Required Action: Check checkpoint IDs, layer choice and identical folds

Local Evidence: src/extract_wavlm_embeddings.py; src/compare_wavlm_vs_wav2vec2.py

Excluded Candidate Ids: P18

Evidence Limit: Local evidence inherited from Phase 4 audit; no new runtime validation. Literature claims limited to retained source scope.
