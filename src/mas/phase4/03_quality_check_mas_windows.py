
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[3]

MAS_FILE = ROOT / "data/processed/MAS/mas_window_features_5s.csv"
VERBIO_FILE = ROOT / "data/processed/VerBIO/verbio_window_features_5s.csv"

REPORT_DIR = ROOT / "reports/mas"
REPORT_FILE = REPORT_DIR / "mas_window_quality_report.txt"
DUPLICATES_FILE = REPORT_DIR / "mas_duplicate_windows.csv"


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    if not MAS_FILE.exists():
        raise FileNotFoundError(f"MAS file not found: {MAS_FILE}")

    df = pd.read_csv(MAS_FILE)

    required_metadata = [
        "filename", "audio_filename", "source_video",
        "target", "window_index", "start_sec",
        "end_sec", "window_size", "recording_duration"
    ]

    expected_features = (
        [f"mfcc_{i}_mean" for i in range(1, 14)] +
        [f"mfcc_{i}_std" for i in range(1, 14)] +
        [f"chroma_{i}_mean" for i in range(1, 13)] +
        [f"chroma_{i}_std" for i in range(1, 13)] +
        [
            "zcr_mean", "zcr_std",
            "rms_mean", "rms_std",
            "centroid_mean", "centroid_std",
            "bandwidth_mean", "bandwidth_std",
            "rolloff_mean", "rolloff_std",
            "f0_median", "f0_std", "voiced_ratio"
        ]
    )

    lines = []

    def log(message=""):
        print(message)
        lines.append(str(message))

    log("=" * 65)
    log("MAS WINDOW QUALITY CHECK")
    log("=" * 65)

    log(f"Rows: {len(df)}")
    log(f"Columns: {len(df.columns)}")

    # 1. Metadata
    log("\n1. METADATA CHECK")

    missing_metadata_columns = [
        col for col in required_metadata
        if col not in df.columns
    ]

    log(f"Missing metadata columns: {missing_metadata_columns}")

    if not missing_metadata_columns:
        missing_metadata_values = df[
            required_metadata
        ].isna().sum()

        log("Missing metadata values:")
        log(missing_metadata_values.to_string())

    # 2. Features
    log("\n2. FEATURE CHECK")

    missing_features = [
        col for col in expected_features
        if col not in df.columns
    ]

    extra_features = [
        col for col in df.columns
        if col not in required_metadata
        and col not in expected_features
    ]

    log(f"Expected features: {len(expected_features)}")
    log(f"Found expected features: {len(expected_features) - len(missing_features)}")
    log(f"Missing features: {missing_features}")
    log(f"Unexpected columns: {extra_features}")

    numeric_features = [
        col for col in expected_features
        if col in df.columns
    ]

    non_numeric = [
        col for col in numeric_features
        if not pd.api.types.is_numeric_dtype(df[col])
    ]

    log(f"Non-numeric features: {non_numeric}")

    if numeric_features:
        missing_feature_values = int(
            df[numeric_features].isna().sum().sum()
        )

        infinite_values = int(
            np.isinf(
                df[numeric_features].to_numpy(dtype=float)
            ).sum()
        )

        log(f"Missing feature values: {missing_feature_values}")
        log(f"Infinite feature values: {infinite_values}")

    # 3. Labels
    log("\n3. LABEL CHECK")

    if "target" in df.columns:
        log("Label distribution:")
        log(df["target"].value_counts(dropna=False).to_string())

        invalid_labels = sorted(
            set(df["target"].dropna().unique()) -
            {"stress", "no_stress"}
        )

        log(f"Invalid labels: {invalid_labels}")

    # 4. Window integrity
    log("\n4. WINDOW CHECK")

    if {"start_sec", "end_sec", "window_size"}.issubset(df.columns):
        duration = df["end_sec"] - df["start_sec"]

        log(f"Window size values: {sorted(df['window_size'].unique())}")
        log(f"Duration values: {sorted(duration.unique())}")
        log(f"Windows not exactly 5 seconds: {(duration != 5).sum()}")
        log(f"Incorrect window_size metadata: {(df['window_size'] != 5).sum()}")

        invalid_intervals = (
            (df["start_sec"] < 0) |
            (df["end_sec"] <= df["start_sec"])
        )

        log(f"Invalid time intervals: {invalid_intervals.sum()}")

        if "recording_duration" in df.columns:
            beyond_recording = (
                df["end_sec"] >
                df["recording_duration"] + 1e-6
            )

            log(
                "Windows extending beyond recording duration: "
                f"{beyond_recording.sum()}"
            )

    # 5. Duplicate windows
    log("\n5. DUPLICATE CHECK")

    duplicate_keys = ["filename", "window_index"]

    if set(duplicate_keys).issubset(df.columns):
        duplicates = df[
            df.duplicated(subset=duplicate_keys, keep=False)
        ]

        log(f"Duplicate windows: {len(duplicates)}")

        if not duplicates.empty:
            duplicates.to_csv(DUPLICATES_FILE, index=False)
            log(f"Duplicate report: {DUPLICATES_FILE}")

    # 6. Feature order and compatibility
    log("\n6. MAS - VERBIO FEATURE COMPATIBILITY")

    if VERBIO_FILE.exists():
        verbio = pd.read_csv(VERBIO_FILE)

        mas_features = [
            col for col in expected_features
            if col in df.columns
        ]

        verbio_features = [
            col for col in expected_features
            if col in verbio.columns
        ]

        same_names = set(mas_features) == set(verbio_features)
        same_order = mas_features == verbio_features

        log(f"MAS feature count: {len(mas_features)}")
        log(f"VerBIO feature count: {len(verbio_features)}")
        log(f"Feature names match: {same_names}")
        log(f"Feature order matches: {same_order}")

        if not same_names:
            log(
                "Features only in MAS: "
                f"{sorted(set(mas_features) - set(verbio_features))}"
            )
            log(
                "Features only in VerBIO: "
                f"{sorted(set(verbio_features) - set(mas_features))}"
            )
    else:
        log(f"VerBIO window file not found: {VERBIO_FILE}")

    # 7. Recording-level summary
    log("\n7. RECORDING SUMMARY")

    if "filename" in df.columns:
        log(f"Unique recordings: {df['filename'].nunique()}")
        windows_per_recording = df.groupby("filename").size()

        log(f"Min windows per recording: {windows_per_recording.min()}")
        log(f"Max windows per recording: {windows_per_recording.max()}")
        log(f"Mean windows per recording: {windows_per_recording.mean():.2f}")

    # 8. Final summary
    log("\n8. FINAL SUMMARY")

    checks = {
        "All required metadata columns present": not missing_metadata_columns,
        "All 63 expected features present": len(missing_features) == 0,
        "All features numeric": len(non_numeric) == 0,
        "No missing feature values": (
            numeric_features and
            missing_feature_values == 0
        ),
        "No infinite feature values": (
            numeric_features and
            infinite_values == 0
        ),
        "Only valid labels": (
            "target" in df.columns and
            len(invalid_labels) == 0 and
            df["target"].notna().all()
        ),
        "All windows exactly 5 seconds": (
            "end_sec" in df.columns and
            (df["end_sec"] - df["start_sec"]).eq(5).all()
        ),
        "No duplicate windows": (
            "filename" in df.columns and
            not df.duplicated(subset=duplicate_keys).any()
        )
    }

    for name, passed in checks.items():
        log(f"[{'PASS' if passed else 'FAIL'}] {name}")

    if VERBIO_FILE.exists():
        checks["MAS and VerBIO feature names match"] = same_names
        checks["MAS and VerBIO feature order matches"] = same_order

        log(f"[{'PASS' if same_names else 'FAIL'}] Feature names match")
        log(f"[{'PASS' if same_order else 'FAIL'}] Feature order matches")

    log("\n" + "=" * 65)
    log("QUALITY CHECK FINISHED")
    log("=" * 65)

    REPORT_FILE.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    print(f"\nReport saved to: {REPORT_FILE}")


if __name__ == "__main__":
    main()
