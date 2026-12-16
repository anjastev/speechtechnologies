
from pathlib import Path
from itertools import combinations
import pandas as pd
import re
import json

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "reports/paper/phase1"
OUT.mkdir(parents=True, exist_ok=True)

BASE = ROOT / "data/processed"

GROUP_COLUMNS = [
    "speaker", "speaker_id", "actor", "actor_id",
    "participant", "participant_id", "pid",
    "source_video", "group_id", "group"
]

FILE_COLUMNS = [
    "filename", "filepath", "file_path",
    "audio_path", "path"
]

def split_type(name):
    tokens = re.split(r"[^a-z0-9]+", name.lower())

    if "train" in tokens:
        return "train"
    if "test" in tokens:
        return "test"
    if any(x in tokens for x in [
        "val", "validation", "dev"
    ]):
        return "validation"

    return None

def read_identifiers(path):

    header = pd.read_csv(path, nrows=0)
    mapping = {c.lower(): c for c in header.columns}

    available = [
        c for c in GROUP_COLUMNS + FILE_COLUMNS
        if c in mapping
    ]

    if not available:
        return {}

    df = pd.read_csv(
        path,
        usecols=[mapping[c] for c in available],
        dtype=str
    )

    return {
        c: set(
            df[mapping[c]].dropna()
            .str.strip().str.lower()
        ) - {""}
        for c in available
    }

results = []
details = {}
folders = {}

for path in BASE.rglob("*.csv"):

    split = split_type(path.stem)

    if split:
        folders.setdefault(
            path.parent, []
        ).append((split, path))

for folder, files in folders.items():

    for (split_a, a), (split_b, b) in combinations(
        files, 2
    ):

        if split_a == split_b:
            continue

        # Only compare similarly named split files.
        pattern = (
            r"(?<![a-z0-9])"
            r"(train|test|validation|val|dev)"
            r"(?![a-z0-9])"
        )

        key_a = re.sub(pattern, "SPLIT", a.stem.lower())
        key_b = re.sub(pattern, "SPLIT", b.stem.lower())

        if key_a != key_b:
            continue

        try:
            ids_a = read_identifiers(a)
            ids_b = read_identifiers(b)

            common_columns = set(ids_a) & set(ids_b)

            if not common_columns:
                results.append({
                    "file_a": str(a.relative_to(ROOT)),
                    "file_b": str(b.relative_to(ROOT)),
                    "status": "NO_COMMON_IDENTIFIER"
                })
                continue

            for column in sorted(common_columns):

                overlap = ids_a[column] & ids_b[column]

                if not ids_a[column] or not ids_b[column]:
                    status = "INSUFFICIENT_IDENTIFIERS"
                elif overlap:
                    status = "OVERLAP_REVIEW_REQUIRED"
                else:
                    status = "NO_OVERLAP_FOUND"

                results.append({
                    "file_a": str(a.relative_to(ROOT)),
                    "file_b": str(b.relative_to(ROOT)),
                    "identifier": column,
                    "unique_a": len(ids_a[column]),
                    "unique_b": len(ids_b[column]),
                    "overlap_count": len(overlap),
                    "status": status
                })

                key = (
                    f"{a.relative_to(ROOT)} | "
                    f"{b.relative_to(ROOT)} | {column}"
                )

                details[key] = sorted(overlap)

        except Exception as e:
            results.append({
                "file_a": str(a.relative_to(ROOT)),
                "file_b": str(b.relative_to(ROOT)),
                "status": f"ERROR: {e}"
            })

df = pd.DataFrame(results)

df.to_csv(
    OUT / "data_leakage_audit.csv",
    index=False,
    encoding="utf-8-sig"
)

with open(OUT / "data_leakage_details.json",
          "w", encoding="utf-8") as f:
    json.dump(details, f, indent=2)

print("=" * 70)
print("DATA LEAKAGE AUDIT")
print("=" * 70)

print("Total checks:", len(df))

if not df.empty:
    print(df["status"].value_counts().to_string())

    flagged = df[
        df["status"] == "OVERLAP_REVIEW_REQUIRED"
    ]

    print("\nOVERLAPS REQUIRING REVIEW")
    print(flagged.to_string(index=False))
else:
    print("No compatible split pairs found.")

print("\nSaved to:", OUT)
