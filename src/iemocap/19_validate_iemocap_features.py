
from pathlib import Path
import numpy as np
import pandas as pd


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

IEMOCAP_FEATURES = (
    ROOT / "data" / "processed" / "IEMOCAP"
    / "iemocap_utterance_features.csv"
)

MAS_FEATURES = (
    ROOT / "data" / "processed" / "MAS"
    / "mas_window_features_5s.csv"
)

VERBIO_FEATURES = (
    ROOT / "data" / "processed" / "VerBIO"
    / "regression" / "verbio_regression_train.csv"
)

VERBIO_FEATURE_COLUMNS = (
    ROOT / "data" / "processed" / "VerBIO"
    / "regression" / "verbio_regression_feature_columns.txt"
)

REPORT_DIR = ROOT / "reports" / "iemocap"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

REPORT_TXT = REPORT_DIR / "iemocap_feature_validation_report.txt"
REPORT_CSV = REPORT_DIR / "iemocap_feature_validation.csv"


# ============================================================
# EXPECTED METADATA
# ============================================================

METADATA_COLUMNS = {
    "session",
    "dialog",
    "turn_id",
    "emotion",
    "start",
    "end",
    "duration",
    "valence",
    "arousal",
    "dominance",
    "dialog_type",
    "audio_path",
    "actual_duration",
    "expected_duration",
    "duration_difference",
    "sample_rate",
    "channels",
    "sample_width",
    "duration_match",
}


def load_csv(path):
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    return pd.read_csv(path)


def load_feature_columns(path):
    if not path.exists():
        raise FileNotFoundError(f"Feature column file not found: {path}")

    columns = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    # Support files that contain a header or comma-separated list.
    if len(columns) == 1 and "," in columns[0]:
        columns = [item.strip() for item in columns[0].split(",")]

    return columns


def main():
    print("=" * 70)
    print("IEMOCAP FEATURE VALIDATION")
    print("=" * 70)

    # --------------------------------------------------------
    # LOAD DATA
    # --------------------------------------------------------

    iemocap = load_csv(IEMOCAP_FEATURES)
    mas = load_csv(MAS_FEATURES)
    verbio = load_csv(VERBIO_FEATURES)

    expected_features = load_feature_columns(
        VERBIO_FEATURE_COLUMNS
    )

    print(f"IEMOCAP rows: {len(iemocap)}")
    print(f"MAS rows: {len(mas)}")
    print(f"VerBIO train rows: {len(verbio)}")
    print(f"Expected feature columns: {len(expected_features)}")

    # --------------------------------------------------------
    # FEATURE COLUMN VALIDATION
    # --------------------------------------------------------

    missing_iemocap = [
        col for col in expected_features if col not in iemocap.columns
    ]

    missing_mas = [
        col for col in expected_features if col not in mas.columns
    ]

    missing_verbio = [
        col for col in expected_features if col not in verbio.columns
    ]

    iemocap_feature_order = [
        col for col in iemocap.columns if col in expected_features
    ]

    mas_feature_order = [
        col for col in mas.columns if col in expected_features
    ]

    verbio_feature_order = [
        col for col in verbio.columns if col in expected_features
    ]

    iemocap_order_matches = (
        iemocap_feature_order == expected_features
    )

    mas_order_matches = mas_feature_order == expected_features

    verbio_order_matches = (
        verbio_feature_order == expected_features
    )

    # --------------------------------------------------------
    # NUMERIC VALIDATION
    # --------------------------------------------------------

    feature_data = iemocap[expected_features].apply(
        pd.to_numeric, errors="coerce"
    )

    missing_values = int(feature_data.isna().sum().sum())

    infinite_values = int(
        np.isinf(feature_data.to_numpy(dtype=float)).sum()
    )

    non_numeric_values = 0

    for col in expected_features:
        original_non_missing = iemocap[col].notna()
        converted_missing = feature_data[col].isna()

        non_numeric_values += int(
            (original_non_missing & converted_missing).sum()
        )

    # --------------------------------------------------------
    # DUPLICATE VALIDATION
    # --------------------------------------------------------

    if {"session", "turn_id"}.issubset(iemocap.columns):
        duplicate_ids = int(
            iemocap.duplicated(
                subset=["session", "turn_id"]
            ).sum()
        )
    else:
        duplicate_ids = None

    duplicate_rows = int(iemocap.duplicated().sum())

    # --------------------------------------------------------
    # METADATA VALIDATION
    # --------------------------------------------------------

    required_metadata = [
        "session",
        "turn_id",
        "emotion",
        "valence",
        "arousal",
        "dominance",
    ]

    missing_metadata = [
        col for col in required_metadata if col not in iemocap.columns
    ]

    vad_missing = {}

    for col in ["valence", "arousal", "dominance"]:
        if col in iemocap.columns:
            vad_missing[col] = int(iemocap[col].isna().sum())

    emotion_distribution = (
        iemocap["emotion"].value_counts(dropna=False).to_dict()
        if "emotion" in iemocap.columns
        else {}
    )

    # --------------------------------------------------------
    # FEATURE STATISTICS
    # --------------------------------------------------------

    feature_stats = feature_data.describe().T

    # --------------------------------------------------------
    # BUILD VALIDATION TABLE
    # --------------------------------------------------------

    checks = [
        ("IEMOCAP utterance count", len(iemocap), 10039,
         len(iemocap) == 10039),

        ("Expected feature count", len(expected_features), 63,
         len(expected_features) == 63),

        ("IEMOCAP feature count", len(iemocap_feature_order), 63,
         len(iemocap_feature_order) == 63),

        ("IEMOCAP missing feature columns", len(missing_iemocap), 0,
         len(missing_iemocap) == 0),

        ("MAS missing feature columns", len(missing_mas), 0,
         len(missing_mas) == 0),

        ("VerBIO missing feature columns", len(missing_verbio), 0,
         len(missing_verbio) == 0),

        ("IEMOCAP feature order matches", iemocap_order_matches, True,
         iemocap_order_matches),

        ("MAS feature order matches", mas_order_matches, True,
         mas_order_matches),

        ("VerBIO feature order matches", verbio_order_matches, True,
         verbio_order_matches),

        ("Feature missing values", missing_values, 0,
         missing_values == 0),

        ("Feature infinite values", infinite_values, 0,
         infinite_values == 0),

        ("Feature non-numeric values", non_numeric_values, 0,
         non_numeric_values == 0),

        ("Duplicate utterance IDs", duplicate_ids, 0,
         duplicate_ids == 0 if duplicate_ids is not None else False),

        ("Duplicate complete rows", duplicate_rows, 0,
         duplicate_rows == 0),

        ("Missing required metadata columns",
         len(missing_metadata), 0,
         len(missing_metadata) == 0),
    ]

    validation_df = pd.DataFrame(
        checks,
        columns=["check", "actual", "expected", "passed"]
    )

    validation_df.to_csv(REPORT_CSV, index=False)

    # --------------------------------------------------------
    # TEXT REPORT
    # --------------------------------------------------------

    lines = []

    lines.append("=" * 70)
    lines.append("IEMOCAP FEATURE VALIDATION REPORT")
    lines.append("=" * 70)

    lines.append(f"IEMOCAP rows: {len(iemocap)}")
    lines.append(f"MAS rows: {len(mas)}")
    lines.append(f"VerBIO train rows: {len(verbio)}")
    lines.append(f"Expected audio features: {len(expected_features)}")
    lines.append("")

    lines.append("FEATURE COLUMN CHECK")
    lines.append("-" * 70)
    lines.append(f"IEMOCAP missing features: {missing_iemocap}")
    lines.append(f"MAS missing features: {missing_mas}")
    lines.append(f"VerBIO missing features: {missing_verbio}")
    lines.append(
        f"IEMOCAP feature order matches: {iemocap_order_matches}"
    )
    lines.append(f"MAS feature order matches: {mas_order_matches}")
    lines.append(
        f"VerBIO feature order matches: {verbio_order_matches}"
    )
    lines.append("")

    lines.append("DATA QUALITY")
    lines.append("-" * 70)
    lines.append(f"Missing feature values: {missing_values}")
    lines.append(f"Infinite feature values: {infinite_values}")
    lines.append(f"Non-numeric feature values: {non_numeric_values}")
    lines.append(f"Duplicate utterance IDs: {duplicate_ids}")
    lines.append(f"Duplicate complete rows: {duplicate_rows}")
    lines.append(f"Missing metadata columns: {missing_metadata}")
    lines.append(f"VAD missing values: {vad_missing}")
    lines.append("")

    lines.append("EMOTION DISTRIBUTION")
    lines.append("-" * 70)

    for emotion, count in emotion_distribution.items():
        lines.append(f"{emotion}: {count}")

    lines.append("")
    lines.append("VALIDATION CHECKS")
    lines.append("-" * 70)

    for _, row in validation_df.iterrows():
        status = "PASS" if row["passed"] else "FAIL"
        lines.append(
            f"[{status}] {row['check']}: "
            f"actual={row['actual']} | expected={row['expected']}"
        )

    passed_count = int(validation_df["passed"].sum())
    total_checks = len(validation_df)

    lines.append("")
    lines.append(
        f"Passed checks: {passed_count}/{total_checks}"
    )

    lines.append("")
    lines.append("FEATURE STATISTICS")
    lines.append("-" * 70)
    lines.append(feature_stats.to_string())

    lines.append("")
    lines.append("=" * 70)

    report_text = "\n".join(lines)

    REPORT_TXT.write_text(report_text, encoding="utf-8")

    print("\nVALIDATION SUMMARY")
    print("-" * 70)
    print(validation_df.to_string(index=False))

    print(f"\nPassed checks: {passed_count}/{total_checks}")
    print(f"\nReport saved: {REPORT_TXT}")
    print(f"CSV saved: {REPORT_CSV}")


if __name__ == "__main__":
    main()
