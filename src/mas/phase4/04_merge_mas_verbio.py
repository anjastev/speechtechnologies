
from pathlib import Path
import pandas as pd
import numpy as np


# ============================================================
# PATHS
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[3]

MAS_INPUT = (
    ROOT_DIR
    / "data"
    / "processed"
    / "MAS"
    / "mas_window_features_5s.csv"
)

VERBIO_INPUT = (
    ROOT_DIR
    / "data"
    / "processed"
    / "VerBIO"
    / "verbio_window_features_5s.csv"
)

OUTPUT_DIR = ROOT_DIR / "data" / "processed" / "Combined"
REPORT_DIR = ROOT_DIR / "reports" / "combined"

OUTPUT_FILE = OUTPUT_DIR / "mas_verbio_combined_5s.csv"
REPORT_FILE = REPORT_DIR / "mas_verbio_merge_report.txt"


# ============================================================
# EXPECTED FEATURE SCHEMA — 63 FEATURES
# ============================================================

EXPECTED_FEATURES = []

for i in range(1, 14):
    EXPECTED_FEATURES.extend([
        f"mfcc_{i}_mean",
        f"mfcc_{i}_std",
    ])

for i in range(1, 13):
    EXPECTED_FEATURES.extend([
        f"chroma_{i}_mean",
        f"chroma_{i}_std",
    ])

EXPECTED_FEATURES.extend([
    "zcr_mean",
    "zcr_std",
    "rms_mean",
    "rms_std",
    "centroid_mean",
    "centroid_std",
    "bandwidth_mean",
    "bandwidth_std",
    "rolloff_mean",
    "rolloff_std",
    "f0_median",
    "f0_std",
    "voiced_ratio",
])


# ============================================================
# HELPERS
# ============================================================

def require_columns(df, required_columns, dataset_name):
    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{dataset_name}: missing required columns: {missing}"
        )


def check_feature_schema(df, dataset_name):
    missing = [
        col for col in EXPECTED_FEATURES
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{dataset_name}: missing audio features: {missing}"
        )

    actual_order = [
        col for col in df.columns
        if col in EXPECTED_FEATURES
    ]

    if actual_order != EXPECTED_FEATURES:
        raise ValueError(
            f"{dataset_name}: feature order does not match "
            "the expected 63-feature schema."
        )

    non_numeric = [
        col for col in EXPECTED_FEATURES
        if not pd.api.types.is_numeric_dtype(df[col])
    ]

    if non_numeric:
        raise ValueError(
            f"{dataset_name}: non-numeric features: {non_numeric}"
        )


def check_window_size(df, dataset_name):
    if "window_size" not in df.columns:
        raise ValueError(
            f"{dataset_name}: missing window_size column."
        )

    invalid = ~np.isclose(
        pd.to_numeric(df["window_size"], errors="coerce"),
        5.0
    )

    if invalid.any():
        raise ValueError(
            f"{dataset_name}: found {invalid.sum()} "
            "windows that are not 5 seconds."
        )


def check_features_quality(df, dataset_name):
    features = df[EXPECTED_FEATURES].to_numpy(dtype=float)

    missing_count = int(np.isnan(features).sum())
    infinite_count = int(np.isinf(features).sum())

    if missing_count > 0 or infinite_count > 0:
        raise ValueError(
            f"{dataset_name}: invalid feature values. "
            f"Missing={missing_count}, infinite={infinite_count}"
        )


def format_distribution(series):
    counts = series.value_counts(dropna=False)

    return "\n".join(
        f"  {label}: {count}"
        for label, count in counts.items()
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("MAS + VERBIO DATASET MERGING")
    print("=" * 65)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # 1. LOAD DATASETS
    # --------------------------------------------------------

    if not MAS_INPUT.exists():
        raise FileNotFoundError(
            f"MAS input file not found: {MAS_INPUT}"
        )

    if not VERBIO_INPUT.exists():
        raise FileNotFoundError(
            f"VerBIO input file not found: {VERBIO_INPUT}"
        )

    mas = pd.read_csv(MAS_INPUT)
    verbio = pd.read_csv(VERBIO_INPUT)

    print(f"MAS rows loaded: {len(mas)}")
    print(f"VerBIO rows loaded: {len(verbio)}")

    # --------------------------------------------------------
    # 2. REQUIRED COLUMNS
    # --------------------------------------------------------

    require_columns(
        mas,
        [
            "filename",
            "audio_filename",
            "source_video",
            "target",
            "window_index",
            "start_sec",
            "end_sec",
            "window_size",
            "recording_duration",
        ],
        "MAS"
    )

    require_columns(
        verbio,
        [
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
        ],
        "VerBIO"
    )

    # --------------------------------------------------------
    # 3. FEATURE SCHEMA VALIDATION
    # --------------------------------------------------------

    check_feature_schema(mas, "MAS")
    check_feature_schema(verbio, "VerBIO")

    check_window_size(mas, "MAS")
    check_window_size(verbio, "VerBIO")

    check_features_quality(mas, "MAS")
    check_features_quality(verbio, "VerBIO")

    print("Feature schema: 63 features")
    print("Feature names and order: MATCH")
    print("Feature values: VALID")
    print("Window size: 5 seconds")

    # --------------------------------------------------------
    # 4. VALIDATE MAS LABELS
    # --------------------------------------------------------

    valid_mas_labels = {"stress", "no_stress"}

    mas_labels = set(
        mas["target"].dropna().unique()
    )

    invalid_mas_labels = mas_labels - valid_mas_labels

    if invalid_mas_labels:
        raise ValueError(
            f"MAS contains unexpected labels: "
            f"{invalid_mas_labels}"
        )

    if mas["target"].isna().any():
        raise ValueError("MAS contains missing target labels.")

    # --------------------------------------------------------
    # 5. VALIDATE VERBIO CONTINUOUS LABELS
    # --------------------------------------------------------

    for col in [
        "fused_mean",
        "fused_min",
        "fused_max",
        "fused_std",
    ]:
        verbio[col] = pd.to_numeric(
            verbio[col],
            errors="coerce"
        )

    if verbio["fused_mean"].isna().any():
        raise ValueError(
            "VerBIO contains missing or invalid fused_mean values."
        )

    if not verbio["fused_mean"].between(0, 1).all():
        raise ValueError(
            "VerBIO fused_mean contains values outside [0, 1]."
        )

    # --------------------------------------------------------
    # 6. PREPARE MAS METADATA
    # --------------------------------------------------------

    mas_combined = mas.copy()

    mas_combined["dataset_source"] = "MAS"
    mas_combined["label_type"] = "binary"

    mas_combined["stress_label"] = (
        mas_combined["target"].astype(str)
    )

    mas_combined["stress_score"] = np.nan
    mas_combined["split"] = "not_assigned"

    mas_combined["participant"] = pd.NA
    mas_combined["session"] = pd.NA

    # --------------------------------------------------------
    # 7. PREPARE VERBIO METADATA
    # --------------------------------------------------------

    verbio_combined = verbio.copy()

    verbio_combined["dataset_source"] = "VerBIO"
    verbio_combined["label_type"] = "continuous"

    verbio_combined["stress_label"] = pd.NA
    verbio_combined["stress_score"] = (
        verbio_combined["fused_mean"]
    )

    # Keep VerBIO's original official participant split.
    # No arbitrary binary threshold is applied.

    # --------------------------------------------------------
    # 8. STANDARDIZE IDENTIFIER COLUMNS
    # --------------------------------------------------------

    mas_combined["recording_id"] = (
        mas_combined["audio_filename"].astype(str)
    )

    verbio_combined["recording_id"] = (
        verbio_combined["audio_file"].astype(str)
    )

    # --------------------------------------------------------
    # 9. COMBINE DATASETS
    # --------------------------------------------------------

    combined = pd.concat(
        [mas_combined, verbio_combined],
        ignore_index=True,
        sort=False
    )

    # --------------------------------------------------------
    # 10. DUPLICATE CHECK
    # --------------------------------------------------------

    duplicate_keys = [
        "dataset_source",
        "recording_id",
        "window_index",
    ]

    duplicate_count = int(
        combined.duplicated(
            subset=duplicate_keys
        ).sum()
    )

    if duplicate_count > 0:
        raise ValueError(
            f"Found {duplicate_count} duplicate windows."
        )

    # --------------------------------------------------------
    # 11. FINAL FEATURE AND QUALITY CHECKS
    # --------------------------------------------------------

    combined_features = combined[EXPECTED_FEATURES].to_numpy(
        dtype=float
    )

    combined_missing = int(
        np.isnan(combined_features).sum()
    )

    combined_infinite = int(
        np.isinf(combined_features).sum()
    )

    if combined_missing > 0 or combined_infinite > 0:
        raise ValueError(
            "Combined dataset contains invalid feature values. "
            f"Missing={combined_missing}, "
            f"Infinite={combined_infinite}"
        )

    expected_rows = len(mas) + len(verbio)

    if len(combined) != expected_rows:
        raise ValueError(
            f"Unexpected combined row count: "
            f"{len(combined)} != {expected_rows}"
        )

    # --------------------------------------------------------
    # 12. ORGANIZE COLUMNS
    # --------------------------------------------------------

    preferred_columns = [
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
        "fused_std",
    ]

    ordered_columns = [
        col for col in preferred_columns
        if col in combined.columns
    ]

    ordered_columns += [
        col for col in combined.columns
        if col not in ordered_columns
        and col not in EXPECTED_FEATURES
    ]

    ordered_columns += EXPECTED_FEATURES

    combined = combined[ordered_columns]

    # --------------------------------------------------------
    # 13. SAVE COMBINED DATASET
    # --------------------------------------------------------

    combined.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8"
    )

    # --------------------------------------------------------
    # 14. GENERATE REPORT
    # --------------------------------------------------------

    mas_distribution = format_distribution(
        mas["target"]
    )

    verbio_split_distribution = format_distribution(
        verbio["split"]
    )

    report_lines = [
        "=" * 65,
        "MAS + VERBIO DATASET MERGE REPORT",
        "=" * 65,
        "",
        "INPUT DATASETS",
        "-" * 65,
        f"MAS input: {MAS_INPUT}",
        f"VerBIO input: {VERBIO_INPUT}",
        "",
        "ROW COUNTS",
        "-" * 65,
        f"MAS rows: {len(mas)}",
        f"VerBIO rows: {len(verbio)}",
        f"Combined rows: {len(combined)}",
        f"Expected rows: {expected_rows}",
        "",
        "FEATURE SCHEMA",
        "-" * 65,
        f"Expected features: {len(EXPECTED_FEATURES)}",
        f"MAS features: {len([c for c in mas.columns if c in EXPECTED_FEATURES])}",
        f"VerBIO features: {len([c for c in verbio.columns if c in EXPECTED_FEATURES])}",
        "Feature names: MATCH",
        "Feature order: MATCH",
        "",
        "MAS BINARY LABEL DISTRIBUTION",
        "-" * 65,
        mas_distribution,
        "",
        "VERBIO CONTINUOUS STRESS SCORE",
        "-" * 65,
        f"Mean: {verbio['fused_mean'].mean():.6f}",
        f"Std: {verbio['fused_mean'].std():.6f}",
        f"Median: {verbio['fused_mean'].median():.6f}",
        f"Min: {verbio['fused_mean'].min():.6f}",
        f"Max: {verbio['fused_mean'].max():.6f}",
        "",
        "VERBIO OFFICIAL SPLIT DISTRIBUTION",
        "-" * 65,
        verbio_split_distribution,
        "",
        "QUALITY CHECKS",
        "-" * 65,
        f"Duplicate windows: {duplicate_count}",
        f"Missing feature values: {combined_missing}",
        f"Infinite feature values: {combined_infinite}",
        "All windows: 5 seconds",
        "MAS labels: valid",
        "VerBIO fused_mean: valid [0, 1]",
        "",
        "LABEL HANDLING",
        "-" * 65,
        "MAS: binary labels preserved in stress_label.",
        "VerBIO: continuous fused_mean preserved in stress_score.",
        "No arbitrary binary threshold applied to VerBIO.",
        "VerBIO official train/test split preserved.",
        "MAS split marked not_assigned.",
        "",
        "OUTPUT",
        "-" * 65,
        str(OUTPUT_FILE),
        "",
        "STATUS: SUCCESS",
        "=" * 65,
    ]

    report_text = "\n".join(report_lines)

    REPORT_FILE.write_text(
        report_text,
        encoding="utf-8"
    )

    # --------------------------------------------------------
    # 15. TERMINAL SUMMARY
    # --------------------------------------------------------

    print()
    print("=" * 65)
    print("MERGING COMPLETED SUCCESSFULLY")
    print("=" * 65)

    print(f"MAS rows: {len(mas)}")
    print(f"VerBIO rows: {len(verbio)}")
    print(f"Combined rows: {len(combined)}")
    print(f"Feature columns: {len(EXPECTED_FEATURES)}")
    print(f"Duplicate windows: {duplicate_count}")
    print(f"Missing feature values: {combined_missing}")
    print(f"Infinite feature values: {combined_infinite}")

    print()
    print("MAS labels:")
    print(mas_distribution)

    print()
    print("VerBIO split:")
    print(verbio_split_distribution)

    print()
    print(f"CSV saved: {OUTPUT_FILE}")
    print(f"Report saved: {REPORT_FILE}")

    print("=" * 65)


if __name__ == "__main__":
    main()
