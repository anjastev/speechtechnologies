
import pandas as pd
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]

REPORT_DIR = (
    PROJECT_ROOT / "data" / "processed" / "MAS"
    / "reports" / "phase5"
)

PREDICTIONS_PATH = REPORT_DIR / "oof_predictions.csv"

OUTPUT_PATH = REPORT_DIR / "detailed_error_analysis.csv"


print("=" * 65)
print("PHASE 5.4 - DETAILED ERROR ANALYSIS")
print("=" * 65)


# Load out-of-fold predictions
df = pd.read_csv(PREDICTIONS_PATH)

df["correct"] = df["actual"] == df["predicted"]

# --------------------------------------------------
# 1. ERROR TYPES
# --------------------------------------------------

print("\n--- ERROR TYPES ---")

error_types = (
    df[~df["correct"]]
    .groupby(["actual", "predicted"])
    .size()
    .reset_index(name="count")
)

print(error_types.to_string(index=False))


# --------------------------------------------------
# 2. SOURCE VIDEO ANALYSIS
# --------------------------------------------------

print("\n--- SOURCE VIDEO ANALYSIS ---")

source_summary = (
    df.groupby("source_video")
    .agg(
        total_clips=("filename", "count"),
        incorrect_clips=("correct", lambda x: (~x).sum())
    )
    .reset_index()
)

source_summary["error_rate"] = (
    source_summary["incorrect_clips"]
    / source_summary["total_clips"]
)

# Focus on sources with at least 3 clips
reliable_sources = source_summary[
    source_summary["total_clips"] >= 3
].copy()

reliable_sources = reliable_sources.sort_values(
    by=["error_rate", "total_clips"],
    ascending=[False, False]
)

print("\nSources with at least 3 clips:")
print(reliable_sources.to_string(index=False))


# --------------------------------------------------
# 3. CLASSIFICATION PATTERNS PER SOURCE
# --------------------------------------------------

print("\n--- SOURCE CLASSIFICATION PATTERNS ---")

source_patterns = (
    df.groupby(["source_video", "actual", "predicted"])
    .size()
    .reset_index(name="count")
)

print(
    source_patterns.sort_values(
        by=["source_video", "count"],
        ascending=[True, False]
    ).to_string(index=False)
)


# --------------------------------------------------
# 4. SAVE COMBINED ANALYSIS
# --------------------------------------------------

source_summary.to_csv(OUTPUT_PATH, index=False)

print("\nDetailed analysis saved to:")
print(OUTPUT_PATH)

print("\nDetailed error analysis completed!")
