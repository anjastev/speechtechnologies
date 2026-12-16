
from pathlib import Path
import numpy as np
import pandas as pd

MAS_PATH = Path("data/processed/MAS/mas_audio_features.csv")
VERBIO_PATH = Path("data/processed/VerBIO/verbio_audio_features.csv")

OUTPUT_PATH = Path(
    "data/processed/VerBIO/verbio_audio_features_mas_compatible.csv"
)

REPORT_PATH = Path(
    "reports/verbio/verbio_mas_alignment_report.txt"
)

# MAS column name -> VerBIO column name
FEATURE_RENAME_MAP = {
    "centroid_mean": "spectral_centroid_mean",
    "centroid_std": "spectral_centroid_std",
    "bandwidth_mean": "spectral_bandwidth_mean",
    "bandwidth_std": "spectral_bandwidth_std",
    "rolloff_mean": "spectral_rolloff_mean",
    "rolloff_std": "spectral_rolloff_std",
}

METADATA_COLUMNS = {
    "recording_id",
    "session",
    "participant_id",
    "split",
    "audio_path",
    "annotation_path",
    "audio_duration_seconds",
    "annotation_rows",
    "fused_mean",
    "fused_min",
    "fused_max",
    "label",
    "stress",
    "stress_label",
    "filename",
    "file_path",
    "path",
}


def get_feature_columns(df):
    return [
        col for col in df.columns
        if col not in METADATA_COLUMNS
        and pd.api.types.is_numeric_dtype(df[col])
    ]


def main():

    if not MAS_PATH.exists():
        raise FileNotFoundError(f"MAS file not found: {MAS_PATH}")

    if not VERBIO_PATH.exists():
        raise FileNotFoundError(f"VerBIO file not found: {VERBIO_PATH}")

    mas = pd.read_csv(MAS_PATH)
    verbio = pd.read_csv(VERBIO_PATH)

    mas_features = get_feature_columns(mas)
    verbio_features = get_feature_columns(verbio)

    print("=" * 70)
    print("MAS - VERBIO FEATURE ALIGNMENT")
    print("=" * 70)

    print(f"MAS recordings: {len(mas)}")
    print(f"MAS numeric feature columns: {len(mas_features)}")
    print(f"VerBIO recordings: {len(verbio)}")
    print(f"VerBIO numeric feature columns: {len(verbio_features)}")

    # Rename VerBIO columns to match MAS naming.
    reverse_map = {
        verbio_name: mas_name
        for mas_name, verbio_name in FEATURE_RENAME_MAP.items()
    }

    aligned = verbio.rename(columns=reverse_map).copy()

    # Recalculate feature names after renaming.
    aligned_features = get_feature_columns(aligned)

    missing = [
        col for col in mas_features
        if col not in aligned_features
    ]

    additional = [
        col for col in aligned_features
        if col not in mas_features
    ]

    if missing or additional:
        raise ValueError(
            f"Feature mismatch remains.\n"
            f"Missing from VerBIO: {missing}\n"
            f"Additional in VerBIO: {additional}"
        )

    # Keep metadata first, followed by features in exact MAS order.
    metadata = [
        col for col in aligned.columns
        if col not in aligned_features
    ]

    aligned = aligned[metadata + mas_features]

    # Check all feature values.
    matrix = aligned[mas_features].to_numpy(dtype=float)

    if not np.isfinite(matrix).all():
        raise ValueError(
            "NaN or infinite values found in aligned features."
        )

    # Final validation.
    if mas_features != [
        col for col in aligned.columns if col in mas_features
    ]:
        raise ValueError("Feature order validation failed.")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    aligned.to_csv(
        OUTPUT_PATH,
        index=False,
        encoding="utf-8-sig"
    )

    report_lines = [
        "MAS - VERBIO FEATURE ALIGNMENT REPORT",
        "=" * 70,
        f"MAS recordings: {len(mas)}",
        f"VerBIO recordings: {len(verbio)}",
        f"MAS feature count: {len(mas_features)}",
        f"VerBIO original feature count: {len(verbio_features)}",
        f"Aligned feature count: {len(mas_features)}",
        "",
        "RENAMED FEATURES:",
    ]

    for mas_name, verbio_name in FEATURE_RENAME_MAP.items():
        report_lines.append(f"{verbio_name} -> {mas_name}")

    report_lines.extend([
        "",
        "FEATURE ORDER:",
        *mas_features,
        "",
        f"Output: {OUTPUT_PATH}",
        "",
        "NOTE:",
        "Only column names and column order were aligned.",
        "Feature values were not modified.",
        "Extraction parameter equivalence has not yet been verified."
    ])

    REPORT_PATH.write_text(
        "\n".join(report_lines),
        encoding="utf-8"
    )

    print("\nAlignment completed successfully.")
    print(f"Aligned feature count: {len(mas_features)}")
    print(f"Output: {OUTPUT_PATH}")
    print(f"Report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
