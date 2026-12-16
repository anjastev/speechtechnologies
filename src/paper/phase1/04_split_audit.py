
from pathlib import Path
import pandas as pd
import json

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "reports/paper/phase1"
OUT.mkdir(parents=True, exist_ok=True)

BASE = ROOT / "data/processed"

GROUP_COLUMNS = [
    "speaker", "speaker_id", "actor", "actor_id",
    "participant", "participant_id", "source_video",
    "pid", "session", "group", "group_id"
]

LABEL_COLUMNS = [
    "emotion", "target", "label",
    "stress", "stress_label", "class"
]

results = []
distributions = {}

for path in sorted(BASE.rglob("*.csv")):

    name = path.stem.lower()

    if not any(x in name for x in [
        "train", "test", "validation", "val",
        "dev", "split"
    ]):
        continue

    relative = path.relative_to(ROOT).as_posix()

    try:
        header = pd.read_csv(path, nrows=0)
        columns = {c.lower(): c for c in header.columns}

        selected = [
            columns[c]
            for c in GROUP_COLUMNS + LABEL_COLUMNS
            if c in columns
        ]

        if "split" in columns:
            selected.append(columns["split"])

        selected = list(dict.fromkeys(selected))

        if not selected:
            selected = [header.columns[0]]

        df = pd.read_csv(
            path,
            usecols=selected,
            low_memory=False
        )

        result = {
            "file": relative,
            "samples": len(df)
        }

        details = {}

        for group in GROUP_COLUMNS:
            if group in columns:
                col = columns[group]
                result[f"unique_{group}"] = (
                    df[col].nunique()
                )

        for label in LABEL_COLUMNS:
            if label in columns:
                col = columns[label]
                counts = df[col].value_counts(
                    dropna=False
                )

                details[label] = {
                    str(k): int(v)
                    for k, v in counts.items()
                }

        if "split" in columns:
            details["split"] = {
                str(k): int(v)
                for k, v in df[
                    columns["split"]
                ].value_counts(dropna=False).items()
            }

        distributions[relative] = details
        results.append(result)

    except Exception as e:
        results.append({
            "file": relative,
            "error": str(e)
        })

df = pd.DataFrame(results)
df.to_csv(
    OUT / "split_audit.csv",
    index=False,
    encoding="utf-8-sig"
)

with open(OUT / "split_distributions.json",
          "w", encoding="utf-8") as f:
    json.dump(distributions, f, indent=2)

print("=" * 70)
print("DATA SPLIT AUDIT")
print("=" * 70)

print("Inspected files:", len(df))

if not df.empty:
    print(df.fillna("-").to_string(index=False))

print("\nSaved to:", OUT)
