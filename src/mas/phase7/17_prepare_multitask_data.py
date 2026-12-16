
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[3]

COMBINED_FILE = ROOT / "data/processed/Combined/mas_verbio_combined_5s.csv"

MAS_TRAIN_FILE = ROOT / "data/processed/MAS/mas_train_group_split.csv"
MAS_TEST_FILE = ROOT / "data/processed/MAS/mas_test_group_split.csv"

FEATURE_FILE = (
    ROOT / "data/processed/VerBIO/regression/"
    "verbio_regression_feature_columns.txt"
)

OUTPUT_DIR = ROOT / "data/processed/Combined/multitask"
REPORT_DIR = ROOT / "reports/combined/phase4"


def load_features():
    with open(FEATURE_FILE, "r", encoding="utf-8") as file:
        features = [line.strip() for line in file if line.strip()]

    if len(features) != 63:
        raise ValueError(f"Expected 63 features, found {len(features)}")

    return features


def prepare_mas(features):
    print("\nPreparing MAS...")

    train = pd.read_csv(MAS_TRAIN_FILE, low_memory=False)
    test = pd.read_csv(MAS_TEST_FILE, low_memory=False)

    for name, df in [("MAS train", train), ("MAS test", test)]:
        required = ["filename", "source_video", "target"] + features
        missing = [col for col in required if col not in df.columns]

        if missing:
            raise ValueError(f"{name} missing columns: {missing}")

    train_videos = set(train["source_video"].dropna())
    test_videos = set(test["source_video"].dropna())
    overlap = train_videos.intersection(test_videos)

    if overlap:
        raise ValueError(f"MAS video leakage: {len(overlap)} videos")

    allowed_labels = {"no_stress", "stress"}

    if not set(train["target"].dropna()).issubset(allowed_labels):
        raise ValueError("Unexpected MAS train labels")

    if not set(test["target"].dropna()).issubset(allowed_labels):
        raise ValueError("Unexpected MAS test labels")

    metadata = [
        "dataset_source",
        "label_type",
        "filename",
        "source_video",
        "target",
        "stress_label",
        "window_index",
        "start_sec",
        "end_sec",
    ]

    columns = metadata + features

    for name, df in [("MAS train", train), ("MAS test", test)]:
        for col in metadata:
            if col not in df.columns:
                raise ValueError(f"{name} missing metadata column: {col}")

    train = train[columns].copy()
    test = test[columns].copy()

    train["split"] = "train"
    test["split"] = "test"

    print(f"MAS train windows: {len(train)}")
    print(f"MAS test windows: {len(test)}")
    print(f"MAS train videos: {len(train_videos)}")
    print(f"MAS test videos: {len(test_videos)}")
    print(f"MAS overlapping videos: {len(overlap)}")

    return train, test


def prepare_verbio(combined, features):
    print("\nPreparing VerBIO...")

    verbio = combined[combined["dataset_source"] == "VerBIO"].copy()

    required = [
        "stress_score",
        "split",
        "participant",
        "filename",
        "recording_id",
    ] + features

    missing = [col for col in required if col not in verbio.columns]

    if missing:
        raise ValueError(f"VerBIO missing columns: {missing}")

    verbio = verbio[verbio["split"].isin(["train", "test"])].copy()

    if verbio["stress_score"].isna().any():
        raise ValueError("VerBIO contains missing stress scores")

    if not verbio["stress_score"].between(0, 1).all():
        raise ValueError("VerBIO scores outside [0, 1]")

    train = verbio[verbio["split"] == "train"].copy()
    test = verbio[verbio["split"] == "test"].copy()

    train_participants = set(train["participant"].dropna())
    test_participants = set(test["participant"].dropna())
    overlap = train_participants.intersection(test_participants)

    if overlap:
        raise ValueError(
            f"VerBIO participant leakage: {len(overlap)} participants"
        )

    metadata = [
        "dataset_source",
        "label_type",
        "filename",
        "participant",
        "recording_id",
        "target",
        "stress_score",
        "split",
        "window_index",
        "start_sec",
        "end_sec",
    ]

    columns = metadata + features
    train = train[columns].copy()
    test = test[columns].copy()

    print(f"VerBIO train windows: {len(train)}")
    print(f"VerBIO test windows: {len(test)}")
    print(f"VerBIO train participants: {len(train_participants)}")
    print(f"VerBIO test participants: {len(test_participants)}")
    print(f"VerBIO overlapping participants: {len(overlap)}")

    return train, test


def save_outputs(mas_train, mas_test, verbio_train, verbio_test, features):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    outputs = {
        "mas_train.csv": mas_train,
        "mas_test.csv": mas_test,
        "verbio_train.csv": verbio_train,
        "verbio_test.csv": verbio_test,
    }

    for filename, df in outputs.items():
        path = OUTPUT_DIR / filename
        df.to_csv(path, index=False)
        print(f"Saved: {path}")

    report = f"""
MULTI-TASK EXPERIMENT DATA PREPARATION
======================================

Shared audio features: {len(features)}

MAS - Binary classification
Train windows: {len(mas_train)}
Test windows: {len(mas_test)}

MAS train labels:
{mas_train["target"].value_counts().to_string()}

MAS test labels:
{mas_test["target"].value_counts().to_string()}

MAS train videos: {mas_train["source_video"].nunique()}
MAS test videos: {mas_test["source_video"].nunique()}

VerBIO - Continuous regression
Train windows: {len(verbio_train)}
Test windows: {len(verbio_test)}

VerBIO train score mean: {verbio_train["stress_score"].mean():.6f}
VerBIO test score mean: {verbio_test["stress_score"].mean():.6f}

Split policy:
- MAS: saved video-independent split (439/127).
- VerBIO: official participant-independent split.
- No new random split created.

Target policy:
- MAS: binary stress classification.
- VerBIO: continuous fused stress score.
- Targets remain separate.
"""

    report_path = REPORT_DIR / "multitask_data_preparation_report.txt"
    report_path.write_text(report, encoding="utf-8")

    print(f"\nReport saved: {report_path}")


def main():
    print("Loading combined dataset...")

    combined = pd.read_csv(COMBINED_FILE, low_memory=False)
    features = load_features()

    print(f"Combined rows: {len(combined)}")
    print(f"Shared features: {len(features)}")

    mas_train, mas_test = prepare_mas(features)

    verbio_train, verbio_test = prepare_verbio(combined, features)

    save_outputs(
        mas_train,
        mas_test,
        verbio_train,
        verbio_test,
        features,
    )

    print("\n" + "=" * 50)
    print("MULTI-TASK DATA PREPARATION COMPLETED")
    print("=" * 50)


if __name__ == "__main__":
    main()
