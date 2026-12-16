
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 1. PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    ROOT / "data" / "processed" / "VerBIO"
    / "verbio_window_features_5s.csv"
)

OUTPUT_DIR = ROOT / "data" / "processed" / "VerBIO" / "regression"
REPORT_DIR = ROOT / "reports" / "verbio" / "regression"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. CONFIGURATION
# ============================================================

TARGET_COLUMN = "fused_mean"
SPLIT_COLUMN = "split"
GROUP_COLUMN = "participant"

EXPECTED_FEATURE_COUNT = 63

METADATA_COLUMNS = {
    "session",
    "participant",
    "split",
    "window_index",
    "start_sec",
    "end_sec",
    "window_size",
    "annotation_file",
    "audio_file",
    "fused_mean",
    "fused_min",
    "fused_max",
    "fused_std",
}


# ============================================================
# 3. LOAD DATA
# ============================================================

print("=" * 70)
print("VERBIO - REGRESSION DATA PREPARATION")
print("=" * 70)

if not INPUT_PATH.is_file():
    raise FileNotFoundError(f"Input file not found: {INPUT_PATH}")

df = pd.read_csv(INPUT_PATH, low_memory=False)

print("Input rows:", len(df))
print("Input columns:", len(df.columns))


# ============================================================
# 4. VALIDATE REQUIRED COLUMNS
# ============================================================

required_columns = [
    TARGET_COLUMN,
    SPLIT_COLUMN,
    GROUP_COLUMN,
]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(f"Required column missing: {column}")

if df[required_columns].isnull().any().any():
    raise ValueError("Missing values found in target, split or participant.")


# ============================================================
# 5. VALIDATE SPLIT VALUES
# ============================================================

df[SPLIT_COLUMN] = df[SPLIT_COLUMN].astype(str).str.strip().str.lower()

valid_splits = {"train", "test"}
found_splits = set(df[SPLIT_COLUMN].unique())

if found_splits != valid_splits:
    raise ValueError(
        f"Unexpected split values. Found: {found_splits}"
    )


# ============================================================
# 6. IDENTIFY AUDIO FEATURES
# ============================================================

feature_columns = [
    column
    for column in df.columns
    if column not in METADATA_COLUMNS
]

if len(feature_columns) != EXPECTED_FEATURE_COUNT:
    raise ValueError(
        f"Expected {EXPECTED_FEATURE_COUNT} audio features, "
        f"found {len(feature_columns)}."
    )

# Convert feature columns to numeric.
for column in feature_columns:
    df[column] = pd.to_numeric(df[column], errors="coerce")

# Validate feature values.
if df[feature_columns].isnull().any().any():
    bad_columns = df[feature_columns].columns[
        df[feature_columns].isnull().any()
    ].tolist()
    raise ValueError(f"Missing/non-numeric feature values: {bad_columns}")

if not np.isfinite(df[feature_columns].to_numpy()).all():
    raise ValueError("Infinite feature values detected.")


# ============================================================
# 7. VALIDATE CONTINUOUS TARGET
# ============================================================

df[TARGET_COLUMN] = pd.to_numeric(
    df[TARGET_COLUMN],
    errors="coerce"
)

if df[TARGET_COLUMN].isnull().any():
    raise ValueError("Invalid fused_mean values detected.")

if not df[TARGET_COLUMN].between(0.0, 1.0).all():
    raise ValueError("fused_mean contains values outside [0, 1].")


# ============================================================
# 8. CREATE OFFICIAL TRAIN/TEST DATASETS
# ============================================================

train_df = df[df[SPLIT_COLUMN] == "train"].copy()
test_df = df[df[SPLIT_COLUMN] == "test"].copy()

if train_df.empty or test_df.empty:
    raise ValueError("Train or test set is empty.")

train_participants = set(train_df[GROUP_COLUMN].astype(str))
test_participants = set(test_df[GROUP_COLUMN].astype(str))

overlap = train_participants.intersection(test_participants)

if overlap:
    raise ValueError(
        f"Participant leakage detected: {sorted(overlap)}"
    )


# ============================================================
# 9. SAVE DATASETS
# ============================================================

train_path = OUTPUT_DIR / "verbio_regression_train.csv"
test_path = OUTPUT_DIR / "verbio_regression_test.csv"
features_path = OUTPUT_DIR / "verbio_regression_feature_columns.txt"

train_df.to_csv(train_path, index=False)
test_df.to_csv(test_path, index=False)

features_path.write_text(
    "\n".join(feature_columns),
    encoding="utf-8"
)


# ============================================================
# 10. TARGET DISTRIBUTION
# ============================================================

target_summary = pd.DataFrame([
    {
        "split": "train",
        "rows": len(train_df),
        "participants": train_df[GROUP_COLUMN].nunique(),
        "target_mean": train_df[TARGET_COLUMN].mean(),
        "target_std": train_df[TARGET_COLUMN].std(),
        "target_min": train_df[TARGET_COLUMN].min(),
        "target_median": train_df[TARGET_COLUMN].median(),
        "target_max": train_df[TARGET_COLUMN].max(),
    },
    {
        "split": "test",
        "rows": len(test_df),
        "participants": test_df[GROUP_COLUMN].nunique(),
        "target_mean": test_df[TARGET_COLUMN].mean(),
        "target_std": test_df[TARGET_COLUMN].std(),
        "target_min": test_df[TARGET_COLUMN].min(),
        "target_median": test_df[TARGET_COLUMN].median(),
        "target_max": test_df[TARGET_COLUMN].max(),
    }
])

target_summary.to_csv(
    REPORT_DIR / "verbio_regression_target_summary.csv",
    index=False
)


# ============================================================
# 11. REPORT
# ============================================================

report_lines = [
    "VERBIO REGRESSION DATA PREPARATION",
    "=" * 60,
    f"Input file: {INPUT_PATH}",
    f"Total rows: {len(df)}",
    f"Audio feature count: {len(feature_columns)}",
    f"Target: {TARGET_COLUMN}",
    "Target type: continuous",
    "Target range: [0, 1]",
    "",
    f"Train rows: {len(train_df)}",
    f"Train participants: {train_df[GROUP_COLUMN].nunique()}",
    f"Test rows: {len(test_df)}",
    f"Test participants: {test_df[GROUP_COLUMN].nunique()}",
    f"Participant overlap: {len(overlap)}",
    "",
    f"Train target mean: {train_df[TARGET_COLUMN].mean():.6f}",
    f"Test target mean: {test_df[TARGET_COLUMN].mean():.6f}",
    "",
    "Validation:",
    "- Required columns: PASS",
    "- 63 numeric audio features: PASS",
    "- Missing feature values: 0",
    "- Infinite feature values: 0",
    "- Target values within [0, 1]: PASS",
    "- Official train/test split: PASS",
    "- Participant-independent split: PASS",
    "",
    f"Train output: {train_path}",
    f"Test output: {test_path}",
]

report_path = REPORT_DIR / "verbio_regression_preparation_report.txt"

report_path.write_text(
    "\n".join(report_lines),
    encoding="utf-8"
)


# ============================================================
# 12. PRINT SUMMARY
# ============================================================

print("\nTARGET DISTRIBUTION:")
print(target_summary.to_string(index=False))

print("\nFEATURE COUNT:", len(feature_columns))
print("TRAIN ROWS:", len(train_df))
print("TEST ROWS:", len(test_df))
print("TRAIN PARTICIPANTS:", len(train_participants))
print("TEST PARTICIPANTS:", len(test_participants))
print("PARTICIPANT OVERLAP:", len(overlap))

print("\nSaved:")
print(train_path)
print(test_path)
print(features_path)
print(report_path)

print("\nVerBIO regression preparation completed successfully.")
