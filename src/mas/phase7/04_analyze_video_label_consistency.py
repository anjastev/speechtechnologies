
import pandas as pd
import numpy as np

from pathlib import Path


# ============================================================
# 1. PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[3]

TEST_PATH = (
    ROOT / "data" / "processed" / "MAS"
    / "mas_test_group_split.csv"
)

PREDICTIONS_PATH = (
    ROOT / "reports" / "mas" / "phase7"
    / "random_forest_test_predictions.csv"
)

REPORT_DIR = ROOT / "reports" / "mas" / "phase7"
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. LOAD DATA
# ============================================================

print("=" * 70)
print("MAS - VIDEO LABEL CONSISTENCY ANALYSIS")
print("=" * 70)

test_df = pd.read_csv(TEST_PATH, low_memory=False)
predictions_df = pd.read_csv(PREDICTIONS_PATH, low_memory=False)

required_test_columns = [
    "filename",
    "source_video",
    "target",
    "window_index",
    "start_sec",
    "end_sec"
]

required_prediction_columns = [
    "filename",
    "source_video",
    "window_index",
    "actual_label",
    "predicted_label",
    "correct",
    "error_type"
]

for column in required_test_columns:
    if column not in test_df.columns:
        raise ValueError(f"Missing test column: {column}")

for column in required_prediction_columns:
    if column not in predictions_df.columns:
        raise ValueError(f"Missing prediction column: {column}")

# Use identifiers to verify that predictions correspond
# to the correct test windows.
keys = ["filename", "source_video", "window_index"]

if test_df.duplicated(keys).any():
    raise ValueError("Duplicate test window identifiers detected.")

if predictions_df.duplicated(keys).any():
    raise ValueError("Duplicate prediction identifiers detected.")

merged = test_df.merge(
    predictions_df,
    on=keys,
    how="outer",
    suffixes=("_test", "_prediction"),
    indicator=True
)

if not (merged["_merge"] == "both").all():
    raise ValueError(
        "Test windows and prediction records do not match exactly."
    )

if len(merged) != len(test_df):
    raise ValueError("Unexpected number of merged rows.")

if not (
    merged["target"].astype(str)
    == merged["actual_label"].astype(str)
).all():
    raise ValueError("Actual labels do not match the test dataset.")

merged = merged.drop(columns=["_merge"])

print("\nTest windows:", len(test_df))
print("Matched prediction records:", len(predictions_df))
print("Window matching: PASSED")


# ============================================================
# 3. LABEL DISTRIBUTION BY SOURCE VIDEO
# ============================================================

print("\n" + "=" * 70)
print("LABEL DISTRIBUTION BY SOURCE VIDEO")
print("=" * 70)

video_labels = (
    test_df
    .groupby("source_video")
    .agg(
        total_windows=("target", "size"),
        no_stress_windows=(
            "target",
            lambda x: (x == "no_stress").sum()
        ),
        stress_windows=(
            "target",
            lambda x: (x == "stress").sum()
        ),
        unique_labels=("target", "nunique"),
        unique_recordings=("filename", "nunique")
    )
    .reset_index()
)

video_labels["stress_ratio"] = (
    video_labels["stress_windows"]
    / video_labels["total_windows"]
)

video_labels["no_stress_ratio"] = (
    video_labels["no_stress_windows"]
    / video_labels["total_windows"]
)

video_labels["label_pattern"] = np.where(
    video_labels["unique_labels"] == 1,
    "single_label",
    "mixed_labels"
)

video_labels = video_labels.sort_values(
    "total_windows",
    ascending=False
)

print(video_labels.to_string(index=False))

video_labels.to_csv(
    REPORT_DIR / "video_label_distribution.csv",
    index=False
)


# ============================================================
# 4. LABEL CONSISTENCY WITHIN ORIGINAL RECORDINGS
# ============================================================

print("\n" + "=" * 70)
print("LABEL CONSISTENCY WITHIN ORIGINAL RECORDINGS")
print("=" * 70)

recording_labels = (
    test_df
    .groupby(["source_video", "filename"])
    .agg(
        total_windows=("target", "size"),
        unique_labels=("target", "nunique"),
        first_label=("target", "first")
    )
    .reset_index()
)

recording_labels["label_consistent"] = (
    recording_labels["unique_labels"] == 1
)

inconsistent_recordings = recording_labels[
    ~recording_labels["label_consistent"]
].copy()

print("Original recordings:", len(recording_labels))
print(
    "Recordings with one consistent label:",
    int(recording_labels["label_consistent"].sum())
)
print(
    "Recordings with multiple labels:",
    len(inconsistent_recordings)
)

if len(inconsistent_recordings) > 0:
    print("\nInconsistent recordings:")
    print(inconsistent_recordings.to_string(index=False))

recording_labels.to_csv(
    REPORT_DIR / "recording_label_consistency.csv",
    index=False
)


# ============================================================
# 5. MODEL ERRORS BY SOURCE VIDEO
# ============================================================

print("\n" + "=" * 70)
print("MODEL ERRORS BY SOURCE VIDEO")
print("=" * 70)

video_errors = (
    merged
    .groupby("source_video")
    .agg(
        total_windows=("correct", "size"),
        correct_predictions=("correct", "sum"),
        false_positives=(
            "error_type",
            lambda x: (x == "false_positive").sum()
        ),
        false_negatives=(
            "error_type",
            lambda x: (x == "false_negative").sum()
        ),
        actual_stress_windows=(
            "actual_label",
            lambda x: (x == "stress").sum()
        ),
        actual_no_stress_windows=(
            "actual_label",
            lambda x: (x == "no_stress").sum()
        ),
        mean_stress_probability=("stress_probability", "mean")
    )
    .reset_index()
)

video_errors["total_errors"] = (
    video_errors["false_positives"]
    + video_errors["false_negatives"]
)

video_errors["accuracy"] = (
    video_errors["correct_predictions"]
    / video_errors["total_windows"]
)

video_errors["error_rate"] = (
    video_errors["total_errors"]
    / video_errors["total_windows"]
)

video_errors = video_errors.merge(
    video_labels[
        [
            "source_video",
            "stress_ratio",
            "label_pattern",
            "unique_recordings"
        ]
    ],
    on="source_video",
    how="left"
)

video_errors = video_errors.sort_values(
    ["total_errors", "total_windows"],
    ascending=[False, False]
)

print(video_errors.to_string(index=False))

video_errors.to_csv(
    REPORT_DIR / "video_label_error_analysis.csv",
    index=False
)


# ============================================================
# 6. ERROR ANALYSIS BY ORIGINAL RECORDING
# ============================================================

print("\n" + "=" * 70)
print("ERROR ANALYSIS BY ORIGINAL RECORDING")
print("=" * 70)

recording_errors = (
    merged
    .groupby(["source_video", "filename"])
    .agg(
        total_windows=("correct", "size"),
        correct_predictions=("correct", "sum"),
        false_positives=(
            "error_type",
            lambda x: (x == "false_positive").sum()
        ),
        false_negatives=(
            "error_type",
            lambda x: (x == "false_negative").sum()
        ),
        actual_label=("actual_label", "first"),
        predicted_stress_probability=(
            "stress_probability",
            "mean"
        )
    )
    .reset_index()
)

recording_errors["total_errors"] = (
    recording_errors["false_positives"]
    + recording_errors["false_negatives"]
)

recording_errors["accuracy"] = (
    recording_errors["correct_predictions"]
    / recording_errors["total_windows"]
)

recording_errors = recording_errors.sort_values(
    ["total_errors", "total_windows"],
    ascending=[False, False]
)

print(recording_errors.head(30).to_string(index=False))

recording_errors.to_csv(
    REPORT_DIR / "recording_error_analysis.csv",
    index=False
)


# ============================================================
# 7. TEMPORAL ERROR PATTERNS
# ============================================================

print("\n" + "=" * 70)
print("TEMPORAL ERROR PATTERNS")
print("=" * 70)

temporal_df = merged.sort_values(
    ["filename", "window_index"]
).copy()

temporal_df["previous_window_index"] = (
    temporal_df.groupby("filename")["window_index"].shift(1)
)

temporal_df["previous_error_type"] = (
    temporal_df.groupby("filename")["error_type"].shift(1)
)

# Consecutive means adjacent window indices within the same
# original recording, not merely adjacent rows in the CSV.
temporal_df["is_adjacent"] = (
    temporal_df["window_index"]
    == temporal_df["previous_window_index"] + 1
)

temporal_df["consecutive_error"] = (
    temporal_df["is_adjacent"]
    & (temporal_df["error_type"] != "correct")
    & (temporal_df["previous_error_type"] != "correct")
)

adjacent_pairs = temporal_df[
    temporal_df["is_adjacent"]
].copy()

consecutive_error_count = int(
    adjacent_pairs["consecutive_error"].sum()
)

print("Adjacent window pairs:", len(adjacent_pairs))
print(
    "Adjacent pairs where both windows are errors:",
    consecutive_error_count
)

temporal_summary = (
    temporal_df
    .groupby("source_video")
    .agg(
        windows=("correct", "size"),
        errors=("correct", lambda x: (~x).sum()),
        adjacent_error_pairs=("consecutive_error", "sum")
    )
    .reset_index()
)

temporal_summary = temporal_summary.sort_values(
    "adjacent_error_pairs",
    ascending=False
)

print("\nTemporal error summary by video:")
print(temporal_summary.to_string(index=False))

temporal_summary.to_csv(
    REPORT_DIR / "temporal_error_patterns.csv",
    index=False
)


# ============================================================
# 8. OVERALL LABEL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("OVERALL LABEL SUMMARY")
print("=" * 70)

overall_labels = (
    test_df["target"]
    .value_counts()
    .rename_axis("label")
    .reset_index(name="count")
)

overall_labels["percentage"] = (
    overall_labels["count"] / len(test_df) * 100
)

print(overall_labels.to_string(index=False))

overall_labels.to_csv(
    REPORT_DIR / "overall_test_label_distribution.csv",
    index=False
)


# ============================================================
# 9. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("FINAL SUMMARY")
print("=" * 70)

print("Test windows:", len(test_df))
print("Source videos:", test_df["source_video"].nunique())
print("Original recordings:", test_df["filename"].nunique())

print(
    "Videos with only one label:",
    int((video_labels["unique_labels"] == 1).sum())
)

print(
    "Videos with mixed labels:",
    int((video_labels["unique_labels"] > 1).sum())
)

print(
    "Inconsistent original recordings:",
    len(inconsistent_recordings)
)

print(
    "Total model errors:",
    int((~merged["correct"]).sum())
)

print(
    "Adjacent pairs with consecutive errors:",
    consecutive_error_count
)

print("\nReports saved in:")
print(REPORT_DIR)

print("\nVideo label consistency analysis completed successfully.")
