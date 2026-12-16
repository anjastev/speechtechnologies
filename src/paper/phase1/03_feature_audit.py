
from pathlib import Path
import pandas as pd
import numpy as np
import json

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "reports/paper/phase1"
OUT.mkdir(parents=True, exist_ok=True)

BASE = ROOT / "data/processed"

METADATA = {
    "id", "filename", "filepath", "file_path",
    "path", "audio_path", "speaker", "speaker_id",
    "actor", "actor_id", "participant_id",
    "participant", "session", "dataset", "split",
    "label", "target", "emotion", "stress",
    "source_video", "gender", "duration",
    "start", "end", "start_time", "end_time",
    "stress_score", "stress_label", "fold"
}

results = []
schemas = {}

for path in sorted(BASE.rglob("*.csv")):

    relative = path.relative_to(ROOT).as_posix()
    name = path.name.lower()

    if not any(x in name for x in [
        "feature", "embedding", "train", "test",
        "validation", "dev", "wavlm", "wav2vec"
    ]):
        continue

    try:
        header = pd.read_csv(path, nrows=0)

        rows = 0
        missing = 0
        infinite = 0
        numeric_columns = set()

        for chunk in pd.read_csv(
            path, chunksize=2000, low_memory=False
        ):
            rows += len(chunk)

            numeric = chunk.select_dtypes(
                include=[np.number]
            )

            numeric_columns.update(numeric.columns)
            missing += int(chunk.isna().sum().sum())
            infinite += int(
                np.isinf(numeric.to_numpy()).sum()
            )

        candidate_features = [
            c for c in header.columns
            if c in numeric_columns
            and c.lower() not in METADATA
        ]

        schemas[relative] = {
            "columns": list(header.columns),
            "candidate_features": candidate_features
        }

        results.append({
            "file": relative,
            "rows": rows,
            "total_columns": len(header.columns),
            "numeric_columns": len(numeric_columns),
            "candidate_features": len(candidate_features),
            "missing_values": missing,
            "infinite_values": infinite,
            "status": "READ_OK"
        })

    except Exception as e:
        results.append({
            "file": relative,
            "status": f"ERROR: {e}"
        })

df = pd.DataFrame(results)
df.to_csv(
    OUT / "feature_audit.csv",
    index=False,
    encoding="utf-8-sig"
)

with open(OUT / "feature_schemas.json",
          "w", encoding="utf-8") as f:
    json.dump(schemas, f, indent=2)

print("=" * 70)
print("FEATURE AUDIT")
print("=" * 70)

print("Inspected files:", len(df))

if not df.empty:
    print(df.to_string(index=False))

print("\nSaved to:", OUT)
