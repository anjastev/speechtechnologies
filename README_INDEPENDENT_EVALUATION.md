# Independent evaluation — Speech Technologies
**No training. No changes to previous models or thresholds.** Requires the original project plus completed V2, conference_validation and final_optimization scripts and checkpoints. No data or model is included in this small patch.

## PowerShell
From D:\faks\02-speech-technologies (activate existing .venv):
```powershell
Expand-Archive -Path "$env:USERPROFILE\Downloads\speech_independent_evaluation.zip" -DestinationPath "." -Force
python src/independent_evaluation/run.py audit
python src/independent_evaluation/run.py iemocap
```
Audit checks the existing utterance CSV, audio paths, and frozen models. The full run evaluates all eligible IEMOCAP utterances, and all complete nonsilent five-second windows. It prints progress, elapsed time, ETA; feature extraction is cached per utterance. Restart the same command after interruption. There is no fixed time estimate: on CPU, the full corpus can take hours. Optional diagnostic (not paper result):
```powershell
python src/independent_evaluation/run.py iemocap --pilot 200
```
No new labels or recordings used for fit, and no optimization after reviewing scores. Same frozen final emotion, previous/final MAS, V2 MAS and unchanged VerBIO ensemble. Full-utterance SER uses four predeclared shared classes (angry, happy, neutral, sad); no excited-to-happy mapping. All six outputs remain possible in the primary comparison; a separately labeled restricted four-output sensitivity result is secondary. Fear/disgust are omitted from reference labels due to scarcity. Expected reference counts from historic data: 1103/595/1708/1084 = 4490. Other IEMOCAP utterances are available for exploratory VAD associations when duration permits. Stress windows use the original extractors; no short-clip padding, no cross-recording history. Aggregate scores per utterance before Spearman analysis. Cluster bootstrap by speaker; small group count limits interpretation. IEMOCAP contains no direct stress target, so no stress accuracy/MAE claimed. Original IEMOCAP stress analysis already used this corpus; new results are transfer evidence, not wholly unseen stress confirmation.

## Independent labeled stress (access required)
StressDat: https://doi.org/10.31577/cai_2023_5_1233 — data available on noncommercial request to corresponding author. The corpus is Slovak and acted; 0–100 perceived stress rating. Alternate StressID: https://project.inria.fr/stressid/ — academic license and labeled stress, self-reports. BESST: https://speech.fit.vut.cz/software/besst — license form; distinguish experimentally induced load from perceived stress.
After obtaining authorized data put it in data/raw/NEW_STRESS, copy manifest_template.csv there as manifest.csv, and populate with exact original annotation IDs and audio paths (relative to manifest), participant IDs, and target columns:
- stress_label: 0 or 1 **only if provided by source protocol**. Leave blank if not applicable; do not label emotion categories as stress. Record mapping and source in a separate README.
- stress_rating: ratings normalized by source fixed scale (e.g. StressDat 0–100 divided by 100); blank if absent. Never fit normalization on the external test. Do not combine distinct constructs or datasets in one manifest. No rating-derived binary threshold.
- one recording per row, unique IDs, real speaker groups. For time-continuous ratings, create predeclared matched recording-level annotated segments if appropriate.
Run:
```powershell
python src/independent_evaluation/run.py external --manifest data/raw/NEW_STRESS/manifest.csv
```
Metrics are recording-level: five-second window scores averaged per recording, binary decision at frozen train-derived thresholds after averaging (not tuned). Explicit binary labels required for classification metrics; explicit continuous labels required for regression. Cross-language, stimulus/task and target-scale differences must be discussed. The generic manifest adapter is not a download tool and cannot verify provenance or licensing itself.

## Send back only results
```powershell
Compress-Archive -Path reports/independent_evaluation/iemocap/full/* -DestinationPath independent_results.zip -Force
```
If an authorized new stress corpus was evaluated, include reports/independent_evaluation/external/full as well. Do not upload raw speech, cache or trained models just to report metrics.
