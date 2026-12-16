
from pathlib import Path
import numpy as np
import pandas as pd

# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_ROOT = ROOT / "data" / "raw" / "VerBIO"
PROCESSED_ROOT = ROOT / "data" / "processed" / "VerBIO"
MAS_FILE = ROOT / "data" / "processed" / "MAS" / "mas_audio_features.csv"

INPUT_FILE = PROCESSED_ROOT / "verbio_window_features_5s.csv"

REPORT_ROOT = ROOT / "reports" / "verbio"
REPORT_FILE = REPORT_ROOT / "verbio_quality_check_report.txt"

MISSING_PARTICIPANTS_FILE = (
    REPORT_ROOT / "verbio_missing_participants.csv"
)

DUPLICATES_FILE = REPORT_ROOT / "verbio_duplicate_windows.csv"

# ============================================================
# EXPECTED FEATURES
# ============================================================

FEATURE_COLUMNS = []

for i in range(1, 14):
    FEATURE_COLUMNS.extend([
        f"mfcc_{i}_mean",
        f"mfcc_{i}_std"
    ])

for i in range(1, 13):
    FEATURE_COLUMNS.extend([
        f"chroma_{i}_mean",
        f"chroma_{i}_std"
    ])

FEATURE_COLUMNS.extend([
    "zcr_mean", "zcr_std",
    "rms_mean", "rms_std",
    "centroid_mean", "centroid_std",
    "bandwidth_mean", "bandwidth_std",
    "rolloff_mean", "rolloff_std",
    "f0_median", "f0_std",
    "voiced_ratio"
])

EXPECTED_FEATURE_COUNT = 63

# ============================================================
# HELPERS
# ============================================================

def load_official_splits():
    train_file = DATA_ROOT / "train_pid_annotation.csv"
    test_file = DATA_ROOT / "test_pid_annotation.csv"

    if not train_file.exists() or not test_file.exists():
        raise FileNotFoundError(
            "Official participant split files were not found."
        )

    train_df = pd.read_csv(train_file)
    test_df = pd.read_csv(test_file)

    train_ids = set(
        train_df.iloc[:, 0].dropna().astype(str).str.strip()
    )

    test_ids = set(
        test_df.iloc[:, 0].dropna().astype(str).str.strip()
    )

    return train_ids, test_ids


def get_numeric_feature_columns(df):
    return [
        column for column in FEATURE_COLUMNS
        if column in df.columns
    ]


# ============================================================
# MAIN
# ============================================================

def main():
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input CSV not found: {INPUT_FILE}"
        )

    print("=" * 65)
    print("VERBIO WINDOW QUALITY CHECK")
    print("=" * 65)

    df = pd.read_csv(INPUT_FILE)

    report = []

    def log(message=""):
        print(message)
        report.append(str(message))

    log(f"Input file: {INPUT_FILE}")
    log(f"Total rows: {len(df)}")
    log(f"Total columns: {len(df.columns)}")
    log()

    # --------------------------------------------------------
    # 1. REQUIRED METADATA
    # --------------------------------------------------------

    required_metadata = [
        "session",
        "participant",
        "split",
        "window_index",
        "start_sec",
        "end_sec",
        "window_size",
        "fused_mean",
        "fused_min",
        "fused_max",
        "fused_std"
    ]

    missing_metadata = [
        col for col in required_metadata
        if col not in df.columns
    ]

    log("1. REQUIRED METADATA")
    log("-" * 45)

    if missing_metadata:
        log(f"Missing metadata columns: {missing_metadata}")
    else:
        log("All required metadata columns are present.")

    # Stop if essential columns are missing.
    essential = [
        "session", "participant", "split",
        "window_index", "fused_mean"
    ]

    missing_essential = [
        col for col in essential if col not in df.columns
    ]

    if missing_essential:
        raise ValueError(
            f"Cannot continue. Missing essential columns: "
            f"{missing_essential}"
        )

    # --------------------------------------------------------
    # 2. FEATURE COLUMNS
    # --------------------------------------------------------

    log()
    log("2. AUDIO FEATURE CHECK")
    log("-" * 45)

    available_features = get_numeric_feature_columns(df)

    missing_features = [
        col for col in FEATURE_COLUMNS
        if col not in df.columns
    ]

    unexpected_feature_count = len(available_features)

    log(f"Expected features: {EXPECTED_FEATURE_COUNT}")
    log(f"Available expected features: {unexpected_feature_count}")

    if missing_features:
        log(f"Missing features: {missing_features}")
    else:
        log("All expected feature columns are present.")

    if unexpected_feature_count == EXPECTED_FEATURE_COUNT:
        log("Feature count check: PASSED")
    else:
        log("Feature count check: FAILED")

    # --------------------------------------------------------
    # 3. NUMERIC TYPES
    # --------------------------------------------------------

    log()
    log("3. NUMERIC FEATURE TYPES")
    log("-" * 45)

    non_numeric_features = []

    for column in available_features:
        if not pd.api.types.is_numeric_dtype(df[column]):
            non_numeric_features.append(column)

    if non_numeric_features:
        log(f"Non-numeric feature columns: {non_numeric_features}")
    else:
        log("All 63 expected features are numeric.")

    # --------------------------------------------------------
    # 4. MISSING AND INFINITE VALUES
    # --------------------------------------------------------

    log()
    log("4. MISSING AND INFINITE VALUES")
    log("-" * 45)

    if available_features:
        missing_counts = df[available_features].isna().sum()
        missing_total = int(missing_counts.sum())

        infinite_counts = pd.Series({
            col: int(np.isinf(
                pd.to_numeric(df[col], errors="coerce")
            ).sum())
            for col in available_features
        })

        infinite_total = int(infinite_counts.sum())

        log(f"Missing feature values: {missing_total}")
        log(f"Infinite feature values: {infinite_total}")

        if missing_total:
            log("Features with missing values:")
            for col, count in missing_counts.items():
                if count > 0:
                    log(f"  {col}: {count}")

        if infinite_total:
            log("Features with infinite values:")
            for col, count in infinite_counts.items():
                if count > 0:
                    log(f"  {col}: {count}")

    # --------------------------------------------------------
    # 5. DUPLICATE WINDOWS
    # --------------------------------------------------------

    log()
    log("5. DUPLICATE WINDOW CHECK")
    log("-" * 45)

    duplicate_keys = [
        "session", "participant", "window_index"
    ]

    duplicates = df[
        df.duplicated(
            subset=duplicate_keys,
            keep=False
        )
    ].sort_values(duplicate_keys)

    log(f"Duplicate window rows: {len(duplicates)}")

    if not duplicates.empty:
        duplicates.to_csv(
            DUPLICATES_FILE,
            index=False
        )
        log(f"Duplicate details saved to: {DUPLICATES_FILE}")
    else:
        log("No duplicate windows found.")

    # --------------------------------------------------------
    # 6. WINDOW CONSISTENCY
    # --------------------------------------------------------

    log()
    log("6. WINDOW CONSISTENCY")
    log("-" * 45)

    if "window_size" in df.columns:
        wrong_window_size = df[
            df["window_size"] != 5
        ]

        log(f"Rows with window_size != 5: {len(wrong_window_size)}")

    if {"start_sec", "end_sec"}.issubset(df.columns):
        wrong_duration = df[
            (df["end_sec"] - df["start_sec"]) != 5
        ]

        log(f"Rows with duration != 5 seconds: {len(wrong_duration)}")

    if "fused_mean" in df.columns:
        invalid_fused = df[
            (df["fused_mean"] < 0) |
            (df["fused_mean"] > 1) |
            (~np.isfinite(df["fused_mean"]))
        ]

        log(f"Invalid fused_mean values: {len(invalid_fused)}")

        log(
            f"Fused mean: {df['fused_mean'].mean():.6f}"
        )
        log(
            f"Fused std: {df['fused_mean'].std():.6f}"
        )
        log(
            f"Fused min: {df['fused_mean'].min():.6f}"
        )
        log(
            f"Fused median: {df['fused_mean'].median():.6f}"
        )
        log(
            f"Fused max: {df['fused_mean'].max():.6f}"
        )

    # --------------------------------------------------------
    # 7. OFFICIAL TRAIN/TEST SPLIT
    # --------------------------------------------------------

    log()
    log("7. OFFICIAL PARTICIPANT SPLIT")
    log("-" * 45)

    train_ids, test_ids = load_official_splits()

    actual_train_ids = set(
        df.loc[df["split"] == "train", "participant"]
        .astype(str)
    )

    actual_test_ids = set(
        df.loc[df["split"] == "test", "participant"]
        .astype(str)
    )

    actual_overlap = actual_train_ids.intersection(
        actual_test_ids
    )

    missing_train_ids = train_ids - actual_train_ids
    missing_test_ids = test_ids - actual_test_ids

    unexpected_train_ids = actual_train_ids - train_ids
    unexpected_test_ids = actual_test_ids - test_ids

    log(f"Official train participants: {len(train_ids)}")
    log(f"Official test participants: {len(test_ids)}")
    log(f"Participants in output: {df['participant'].nunique()}")
    log(f"Train participants in output: {len(actual_train_ids)}")
    log(f"Test participants in output: {len(actual_test_ids)}")
    log(f"Train/test participant overlap: {len(actual_overlap)}")

    log(f"Missing train participants: {sorted(missing_train_ids)}")
    log(f"Missing test participants: {sorted(missing_test_ids)}")

    if unexpected_train_ids:
        log(f"Unexpected train IDs: {sorted(unexpected_train_ids)}")

    if unexpected_test_ids:
        log(f"Unexpected test IDs: {sorted(unexpected_test_ids)}")

    missing_participant_rows = []

    for pid in sorted(missing_train_ids):
        missing_participant_rows.append({
            "participant": pid,
            "official_split": "train"
        })

    for pid in sorted(missing_test_ids):
        missing_participant_rows.append({
            "participant": pid,
            "official_split": "test"
        })

    pd.DataFrame(
        missing_participant_rows,
        columns=["participant", "official_split"]
    ).to_csv(
        MISSING_PARTICIPANTS_FILE,
        index=False
    )

    log(
        f"Missing participant list saved to: "
        f"{MISSING_PARTICIPANTS_FILE}"
    )

    # Check each participant belongs to only one split.
    participant_split_counts = (
        df.groupby("participant")["split"].nunique()
    )

    split_violations = participant_split_counts[
        participant_split_counts > 1
    ]

    log(
        f"Participants appearing in multiple splits: "
        f"{len(split_violations)}"
    )

    # --------------------------------------------------------
    # 8. TRAIN / TEST WINDOW DISTRIBUTION
    # --------------------------------------------------------

    log()
    log("8. TRAIN / TEST WINDOW DISTRIBUTION")
    log("-" * 45)

    log(
        df.groupby("split").size().to_string()
    )

    log()
    log(
        df.groupby("split")["fused_mean"]
        .agg(["count", "mean", "std", "min", "median", "max"])
        .to_string()
    )

    # --------------------------------------------------------
    # 9. SESSION DISTRIBUTION
    # --------------------------------------------------------

    log()
    log("9. SESSION DISTRIBUTION")
    log("-" * 45)

    session_summary = (
        df.groupby(["session", "split"])
        .size()
        .unstack(fill_value=0)
    )

    log(session_summary.to_string())

    # --------------------------------------------------------
    # 10. FEATURE COMPATIBILITY WITH MAS
    # --------------------------------------------------------

    log()
    log("10. MAS FEATURE COMPATIBILITY")
    log("-" * 45)

    if MAS_FILE.exists():
        mas_df = pd.read_csv(MAS_FILE)

        mas_features = [
            col for col in mas_df.columns
            if col in FEATURE_COLUMNS
        ]

        verbio_features = [
            col for col in df.columns
            if col in FEATURE_COLUMNS
        ]

        same_names = mas_features == verbio_features

        log(f"MAS expected features found: {len(mas_features)}")
        log(f"VerBIO expected features found: {len(verbio_features)}")
        log(f"Same feature order: {same_names}")

        if set(mas_features) == set(verbio_features):
            log("Feature name sets: MATCH")
        else:
            log("Feature name sets: DO NOT MATCH")

        if not same_names:
            log("MAS feature order:")
            log(str(mas_features))
            log("VerBIO feature order:")
            log(str(verbio_features))

    else:
        log("MAS feature file not found. Compatibility check skipped.")

    # --------------------------------------------------------
    # 11. FINAL SUMMARY
    # --------------------------------------------------------

    log()
    log("=" * 65)
    log("FINAL QUALITY CHECK SUMMARY")
    log("=" * 65)

    checks = {
        "63 expected features present":
            len(available_features) == EXPECTED_FEATURE_COUNT
            and not missing_features,

        "No duplicate windows":
            duplicates.empty,

        "No train/test participant overlap":
            len(actual_overlap) == 0,

        "No participant split violations":
            split_violations.empty,

        "All participants belong to official split":
            not unexpected_train_ids and not unexpected_test_ids,

        "All window sizes are 5 seconds":
            "window_size" in df.columns
            and (df["window_size"] == 5).all(),

        "No invalid fused_mean":
            "fused_mean" in df.columns
            and invalid_fused.empty
    }

    for name, passed in checks.items():
        log(f"{'PASS' if passed else 'CHECK'}: {name}")

    log()
    log(f"Report saved to: {REPORT_FILE}")

    with open(REPORT_FILE, "w", encoding="utf-8") as file:
        file.write("\n".join(report))

    print("\nQuality check finished.")


if __name__ == "__main__":
    main()
