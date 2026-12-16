
import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.metrics import confusion_matrix, classification_report


# ============================================================
# 1. PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[3]

TEST_PATH = (
    ROOT / "data" / "processed" / "MAS"
    / "mas_test_group_split.csv"
)

MODEL_PATH = (
    ROOT / "models" / "mas" / "phase7"
    / "random_forest.joblib"
)

METADATA_PATH = (
    ROOT / "models" / "mas" / "phase7"
    / "random_forest_metadata.json"
)

REPORT_DIR = ROOT / "reports" / "mas" / "phase7"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

LABELS = ["no_stress", "stress"]

METADATA_COLUMNS = [
    "dataset_source",
    "label_type",
    "stress_label",
    "stress_score",
    "target",
    "split",
    "session",
    "participant",
    "recording_id",
    "filename",
    "audio_filename",
    "audio_file",
    "source_video",
    "annotation_file",
    "window_index",
    "start_sec",
    "end_sec",
    "window_size",
    "recording_duration",
    "fused_mean",
    "fused_min",
    "fused_max",
    "fused_std"
]


# ============================================================
# 2. LOAD MODEL AND TEST DATA
# ============================================================

print("=" * 70)
print("RANDOM FOREST - DETAILED TEST ERROR ANALYSIS")
print("=" * 70)

test_df = pd.read_csv(TEST_PATH, low_memory=False)
model = joblib.load(MODEL_PATH)

with open(METADATA_PATH, "r", encoding="utf-8") as file:
    model_metadata = json.load(file)

feature_columns = model_metadata["feature_columns"]

if len(feature_columns) != 63:
    raise ValueError("Expected 63 features in model metadata.")

if not all(column in test_df.columns for column in feature_columns):
    raise ValueError("Some model features are missing from test data.")

X_test = test_df[feature_columns].copy()
y_test = test_df["target"].astype(str)

if X_test.isna().any().any():
    raise ValueError("Missing feature values detected.")

if not np.isfinite(X_test.to_numpy()).all():
    raise ValueError("Infinite feature values detected.")

if set(y_test.unique()) != set(LABELS):
    raise ValueError("Unexpected test labels.")

print("\nTest samples:", len(test_df))
print("Features:", len(feature_columns))


# ============================================================
# 3. PREDICTIONS
# ============================================================

print("\nGenerating predictions...")

y_pred = model.predict(X_test)

stress_index = list(model.classes_).index("stress")
stress_probability = model.predict_proba(X_test)[:, stress_index]

predictions = test_df[
    [
        "filename",
        "audio_filename",
        "source_video",
        "window_index",
        "start_sec",
        "end_sec"
    ]
].copy()

predictions["actual_label"] = y_test.to_numpy()
predictions["predicted_label"] = y_pred
predictions["stress_probability"] = stress_probability

predictions["correct"] = (
    predictions["actual_label"]
    == predictions["predicted_label"]
)

predictions["error_type"] = "correct"

predictions.loc[
    (predictions["actual_label"] == "no_stress")
    & (predictions["predicted_label"] == "stress"),
    "error_type"
] = "false_positive"

predictions.loc[
    (predictions["actual_label"] == "stress")
    & (predictions["predicted_label"] == "no_stress"),
    "error_type"
] = "false_negative"

predictions_path = REPORT_DIR / "random_forest_test_predictions.csv"
predictions.to_csv(predictions_path, index=False)

print("Predictions saved:", predictions_path)


# ============================================================
# 4. ERROR SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("ERROR SUMMARY")
print("=" * 70)

total_errors = int((~predictions["correct"]).sum())
false_positives = int(
    (predictions["error_type"] == "false_positive").sum()
)
false_negatives = int(
    (predictions["error_type"] == "false_negative").sum()
)
correct_predictions = int(predictions["correct"].sum())

print("Correct predictions:", correct_predictions)
print("Incorrect predictions:", total_errors)
print("False positives:", false_positives)
print("False negatives:", false_negatives)
print("Total:", len(predictions))

error_summary = pd.DataFrame([
    {"category": "correct", "count": correct_predictions},
    {"category": "false_positive", "count": false_positives},
    {"category": "false_negative", "count": false_negatives}
])

error_summary.to_csv(
    REPORT_DIR / "random_forest_error_summary.csv",
    index=False
)


# ============================================================
# 5. FALSE POSITIVE AND FALSE NEGATIVE DETAILS
# ============================================================

print("\n" + "=" * 70)
print("FALSE POSITIVE EXAMPLES")
print("=" * 70)

fp_df = predictions[
    predictions["error_type"] == "false_positive"
].sort_values(
    "stress_probability",
    ascending=False
)

print(fp_df.head(15).to_string(index=False))

print("\n" + "=" * 70)
print("FALSE NEGATIVE EXAMPLES")
print("=" * 70)

fn_df = predictions[
    predictions["error_type"] == "false_negative"
].sort_values(
    "stress_probability",
    ascending=True
)

print(fn_df.head(15).to_string(index=False))

fp_df.to_csv(
    REPORT_DIR / "random_forest_false_positives.csv",
    index=False
)

fn_df.to_csv(
    REPORT_DIR / "random_forest_false_negatives.csv",
    index=False
)


# ============================================================
# 6. ERROR ANALYSIS BY SOURCE VIDEO
# ============================================================

print("\n" + "=" * 70)
print("ERROR ANALYSIS BY SOURCE VIDEO")
print("=" * 70)

video_analysis = (
    predictions
    .groupby("source_video")
    .agg(
        total_windows=("correct", "size"),
        correct_predictions=("correct", "sum"),
        false_positives=(
            "error_type",
            lambda values: (values == "false_positive").sum()
        ),
        false_negatives=(
            "error_type",
            lambda values: (values == "false_negative").sum()
        ),
        mean_stress_probability=("stress_probability", "mean")
    )
    .reset_index()
)

video_analysis["errors"] = (
    video_analysis["false_positives"]
    + video_analysis["false_negatives"]
)

video_analysis["accuracy"] = (
    video_analysis["correct_predictions"]
    / video_analysis["total_windows"]
)

video_analysis = video_analysis.sort_values(
    ["errors", "total_windows"],
    ascending=[False, False]
)

print(video_analysis.head(20).to_string(index=False))

video_analysis.to_csv(
    REPORT_DIR / "random_forest_errors_by_video.csv",
    index=False
)


# ============================================================
# 7. FEATURE IMPORTANCE
# ============================================================

print("\n" + "=" * 70)
print("RANDOM FOREST FEATURE IMPORTANCE")
print("=" * 70)

if not hasattr(model, "feature_importances_"):
    raise AttributeError(
        "Loaded model does not expose feature_importances_."
    )

importance_df = pd.DataFrame({
    "feature": feature_columns,
    "importance": model.feature_importances_
})

importance_df = importance_df.sort_values(
    "importance",
    ascending=False
).reset_index(drop=True)

importance_df["rank"] = np.arange(1, len(importance_df) + 1)

print("\nTop 20 features:")
print(importance_df.head(20).to_string(index=False))

importance_df.to_csv(
    REPORT_DIR / "random_forest_feature_importance.csv",
    index=False
)


# ============================================================
# 8. FEATURE IMPORTANCE BY FEATURE FAMILY
# ============================================================

def get_feature_family(feature_name):

    if feature_name.startswith("mfcc_"):
        return "MFCC"

    if feature_name.startswith("chroma_"):
        return "Chroma"

    if feature_name.startswith("f0_"):
        return "Pitch (F0)"

    if feature_name.startswith("voiced_ratio"):
        return "Voiced Ratio"

    if feature_name.startswith("zcr_"):
        return "Zero Crossing Rate"

    if feature_name.startswith("rms_"):
        return "RMS Energy"

    if feature_name.startswith("spectral_centroid_"):
        return "Spectral Centroid"

    if feature_name.startswith("spectral_bandwidth_"):
        return "Spectral Bandwidth"

    if feature_name.startswith("spectral_rolloff_"):
        return "Spectral Rolloff"

    return "Other"


importance_df["feature_family"] = (
    importance_df["feature"].apply(get_feature_family)
)

family_importance = (
    importance_df
    .groupby("feature_family")["importance"]
    .agg(["sum", "mean", "count"])
    .reset_index()
    .sort_values("sum", ascending=False)
)

family_importance = family_importance.rename(
    columns={
        "sum": "total_importance",
        "mean": "mean_importance",
        "count": "number_of_features"
    }
)

print("\nImportance by feature family:")
print(family_importance.to_string(index=False))

family_importance.to_csv(
    REPORT_DIR / "random_forest_feature_family_importance.csv",
    index=False
)


# ============================================================
# 9. CLASSIFICATION REPORT AND CONFUSION MATRIX
# ============================================================

report = classification_report(
    y_test,
    y_pred,
    labels=LABELS,
    output_dict=True,
    zero_division=0
)

pd.DataFrame(report).transpose().to_csv(
    REPORT_DIR / "random_forest_detailed_classification_report.csv"
)

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=LABELS
)

cm_df = pd.DataFrame(
    cm,
    index=[f"actual_{label}" for label in LABELS],
    columns=[f"predicted_{label}" for label in LABELS]
)

cm_df.to_csv(
    REPORT_DIR / "random_forest_detailed_confusion_matrix.csv"
)


# ============================================================
# 10. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("FINAL ANALYSIS SUMMARY")
print("=" * 70)

print("Test windows:", len(predictions))
print("Correct:", correct_predictions)
print("Errors:", total_errors)
print("False positives:", false_positives)
print("False negatives:", false_negatives)

print("\nTop 5 important features:")

for _, row in importance_df.head(5).iterrows():
    print(
        f"{row['rank']}. {row['feature']}: "
        f"{row['importance']:.5f}"
    )

print("\nMost error-prone source videos:")

for _, row in video_analysis.head(5).iterrows():
    print(
        f"{row['source_video']}: "
        f"{int(row['errors'])}/{int(row['total_windows'])} errors"
    )

print("\nReports saved in:")
print(REPORT_DIR)

print("\nDetailed error analysis completed successfully.")
