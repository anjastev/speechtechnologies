
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
VERBIO_ROOT = ROOT / "data" / "raw" / "VerBIO"
REPORT_DIR = ROOT / "reports" / "verbio"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

records = []

annotation_files = sorted(
    VERBIO_ROOT.rglob("*_annotation.csv")
)

for file in annotation_files:
    session = file.parent.parent.name
    participant = file.name.split("_")[1]

    audio_file = (
        VERBIO_ROOT
        / session
        / "Audio"
        / f"{session}_{participant}_AUDIO_PPT.wav"
    )

    if not audio_file.exists():
        continue

    df = pd.read_csv(file)

    if not {"Time (s)", "Fused"}.issubset(df.columns):
        continue

    df["Time (s)"] = pd.to_numeric(
        df["Time (s)"], errors="coerce"
    )
    df["Fused"] = pd.to_numeric(
        df["Fused"], errors="coerce"
    )

    df = (
        df.dropna(subset=["Time (s)", "Fused"])
        .sort_values("Time (s)")
        .drop_duplicates(subset=["Time (s)"])
    )

    if len(df) < 3:
        continue

    differences = df["Fused"].diff().dropna()

    records.append({
        "session": session,
        "participant": participant,
        "annotation_file": file.name,
        "rows": len(df),
        "time_start": df["Time (s)"].min(),
        "time_end": df["Time (s)"].max(),
        "mean_fused": df["Fused"].mean(),
        "mean_abs_change": differences.abs().mean(),
        "std_change": differences.std(),
        "max_abs_change": differences.abs().max(),
        "positive_changes": (differences > 0).mean(),
        "negative_changes": (differences < 0).mean(),
        "unchanged": (differences == 0).mean(),
        "lag1_correlation": (
            df["Fused"].iloc[:-1].reset_index(drop=True)
            .corr(
                df["Fused"].iloc[1:].reset_index(drop=True)
            )
        )
    })


result = pd.DataFrame(records)

if result.empty:
    raise RuntimeError("No valid recordings were analyzed.")

result.to_csv(
    REPORT_DIR / "verbio_temporal_recording_analysis.csv",
    index=False
)

print("\nTEMPORAL ANNOTATION ANALYSIS")
print("-" * 65)

columns = [
    "mean_abs_change",
    "std_change",
    "max_abs_change",
    "positive_changes",
    "negative_changes",
    "unchanged",
    "lag1_correlation"
]

print("\nOverall statistics across recordings:")
print(result[columns].agg(["mean", "median", "std", "min", "max"]).round(4))

print("\nRecordings with largest average changes:")
print(
    result.nlargest(10, "mean_abs_change")[
        ["session", "participant", "mean_fused",
         "mean_abs_change", "lag1_correlation"]
    ].round(4).to_string(index=False)
)

print("\nRecordings with smallest average changes:")
print(
    result.nsmallest(10, "mean_abs_change")[
        ["session", "participant", "mean_fused",
         "mean_abs_change", "lag1_correlation"]
    ].round(4).to_string(index=False)
)

print("\nNumber of analyzed recordings:", len(result))
print(
    "\nCSV report:",
    REPORT_DIR / "verbio_temporal_recording_analysis.csv"
)
print("\nAnalysis completed.")
