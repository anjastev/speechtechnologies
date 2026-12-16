
from pathlib import Path
import pandas as pd
import numpy as np


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[3]

MAS_PATH = (
    ROOT / "data/processed/MAS/mas_window_features_5s.csv"
)

VERBIO_PATH = (
    ROOT / "data/processed/VerBIO/verbio_window_features_5s.csv"
)

REPORT_DIR = ROOT / "reports/combined/phase4"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

REPORT_PATH = REPORT_DIR / "mas_verbio_experimental_comparison.txt"
FEATURE_REPORT_PATH = REPORT_DIR / "mas_verbio_feature_comparison.csv"


# ============================================================
# METADATA COLUMNS
# ============================================================

MAS_METADATA = {
    "filename",
    "audio_filename",
    "source_video",
    "target",
    "window_index",
    "start_sec",
    "end_sec",
    "window_size",
    "recording_duration",
}

VERBIO_METADATA = {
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
# LOAD DATA
# ============================================================

def load_data():

    if not MAS_PATH.exists():
        raise FileNotFoundError(f"MAS file not found: {MAS_PATH}")

    if not VERBIO_PATH.exists():
        raise FileNotFoundError(f"VerBIO file not found: {VERBIO_PATH}")

    mas = pd.read_csv(MAS_PATH)
    verbio = pd.read_csv(VERBIO_PATH)

    return mas, verbio


# ============================================================
# FEATURE COMPARISON
# ============================================================

def get_feature_columns(data, metadata_columns):

    return [
        column
        for column in data.columns
        if column not in metadata_columns
    ]


def compare_features(mas_features, verbio_features):

    mas_set = set(mas_features)
    verbio_set = set(verbio_features)

    common = sorted(mas_set & verbio_set)
    only_mas = sorted(mas_set - verbio_set)
    only_verbio = sorted(verbio_set - mas_set)

    same_order = mas_features == verbio_features

    comparison = pd.DataFrame({
        "feature": sorted(mas_set | verbio_set),
        "in_MAS": [
            feature in mas_set
            for feature in sorted(mas_set | verbio_set)
        ],
        "in_VerBIO": [
            feature in verbio_set
            for feature in sorted(mas_set | verbio_set)
        ],
    })

    comparison.to_csv(FEATURE_REPORT_PATH, index=False)

    return common, only_mas, only_verbio, same_order


# ============================================================
# LABEL ANALYSIS
# ============================================================

def analyze_mas_labels(mas):

    if "target" not in mas.columns:
        raise ValueError("MAS target column is missing.")

    labels = mas["target"].value_counts(dropna=False)

    return labels


def analyze_verbio_target(verbio):

    if "fused_mean" not in verbio.columns:
        raise ValueError("VerBIO fused_mean column is missing.")

    target = pd.to_numeric(
        verbio["fused_mean"],
        errors="coerce"
    )

    return target


# ============================================================
# REPORT
# ============================================================

def main():

    print("=" * 70)
    print("MAS + VERBIO - EXPERIMENTAL COMPARISON")
    print("=" * 70)

    mas, verbio = load_data()

    mas_features = get_feature_columns(
        mas,
        MAS_METADATA
    )

    verbio_features = get_feature_columns(
        verbio,
        VERBIO_METADATA
    )

    common, only_mas, only_verbio, same_order = compare_features(
        mas_features,
        verbio_features
    )

    mas_labels = analyze_mas_labels(mas)
    verbio_target = analyze_verbio_target(verbio)

    lines = []

    def add(text=""):
        lines.append(str(text))

    # --------------------------------------------------------
    # DATASET SIZE
    # --------------------------------------------------------

    add("MAS + VERBIO EXPERIMENTAL COMPARISON")
    add("=" * 70)

    add("\n1. DATASET SIZE")
    add(f"MAS windows: {len(mas)}")
    add(f"VerBIO windows: {len(verbio)}")
    add(f"Combined windows: {len(mas) + len(verbio)}")

    # --------------------------------------------------------
    # FEATURE COMPATIBILITY
    # --------------------------------------------------------

    add("\n2. FEATURE COMPATIBILITY")
    add(f"MAS feature count: {len(mas_features)}")
    add(f"VerBIO feature count: {len(verbio_features)}")
    add(f"Common features: {len(common)}")
    add(f"Only MAS: {only_mas}")
    add(f"Only VerBIO: {only_verbio}")
    add(f"Same feature names and order: {same_order}")

    # --------------------------------------------------------
    # LABEL DISTRIBUTION
    # --------------------------------------------------------

    add("\n3. MAS BINARY LABEL DISTRIBUTION")

    for label, count in mas_labels.items():

        percentage = count / len(mas) * 100

        add(
            f"{label}: {count} "
            f"({percentage:.2f}%)"
        )

    # --------------------------------------------------------
    # VERBIO CONTINUOUS TARGET
    # --------------------------------------------------------

    add("\n4. VERBIO CONTINUOUS TARGET")

    add(f"Valid targets: {verbio_target.notna().sum()}")
    add(f"Missing targets: {verbio_target.isna().sum()}")
    add(f"Mean: {verbio_target.mean():.6f}")
    add(f"Std: {verbio_target.std():.6f}")
    add(f"Min: {verbio_target.min():.6f}")
    add(f"Median: {verbio_target.median():.6f}")
    add(f"Max: {verbio_target.max():.6f}")

    outside_range = (
        (verbio_target < 0) |
        (verbio_target > 1)
    ).sum()

    add(f"Targets outside [0, 1]: {outside_range}")

    # --------------------------------------------------------
    # OFFICIAL VERBIO SPLIT
    # --------------------------------------------------------

    add("\n5. VERBIO OFFICIAL SPLIT")

    if "split" in verbio.columns:

        add(
            verbio["split"]
            .value_counts(dropna=False)
            .to_string()
        )

        if "participant" in verbio.columns:

            participants = (
                verbio.groupby("split")["participant"]
                .nunique()
            )

            add("\nUnique participants per split:")
            add(participants.to_string())

            train_ids = set(
                verbio.loc[
                    verbio["split"] == "train",
                    "participant"
                ].dropna()
            )

            test_ids = set(
                verbio.loc[
                    verbio["split"] == "test",
                    "participant"
                ].dropna()
            )

            overlap = train_ids & test_ids

            add(
                f"\nParticipant overlap: {len(overlap)}"
            )

    # --------------------------------------------------------
    # EXPERIMENTAL CONCLUSION
    # --------------------------------------------------------

    add("\n6. EXPERIMENTAL CONCLUSION")

    if (
        len(mas_features) == 63
        and len(verbio_features) == 63
        and same_order
    ):

        add(
            "Both datasets contain 63 audio features "
            "with identical names and column order."
        )

    else:

        add(
            "Feature compatibility requires further inspection."
        )

    add(
        "MAS uses binary stress labels: stress / no_stress."
    )

    add(
        "VerBIO uses continuous stress scores from fused_mean."
    )

    add(
        "The two target types must remain separate."
    )

    add(
        "An arbitrary threshold must not be applied "
        "to VerBIO for the primary experiment."
    )

    add(
        "A possible future approach is multi-task learning "
        "with shared audio representation and separate "
        "classification and regression output heads."
    )

    # --------------------------------------------------------
    # SAVE REPORT
    # --------------------------------------------------------

    REPORT_PATH.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    print("\n".join(lines))

    print("\n" + "=" * 70)
    print("FILES SAVED")
    print("=" * 70)

    print(f"\nText report:\n{REPORT_PATH}")
    print(f"\nFeature comparison:\n{FEATURE_REPORT_PATH}")

    print("\nComparison completed successfully.")


if __name__ == "__main__":
    main()
