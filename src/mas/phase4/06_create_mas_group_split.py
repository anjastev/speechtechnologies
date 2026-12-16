
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


# ============================================================
# PATHS
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[3]

INPUT_FILE = (
    ROOT_DIR
    / "data"
    / "processed"
    / "Combined"
    / "mas_verbio_combined_5s.csv"
)

OUTPUT_DIR = ROOT_DIR / "data" / "processed" / "MAS"
REPORT_DIR = ROOT_DIR / "reports" / "mas"

TRAIN_FILE = OUTPUT_DIR / "mas_train_group_split.csv"
TEST_FILE = OUTPUT_DIR / "mas_test_group_split.csv"
REPORT_FILE = REPORT_DIR / "mas_group_split_report.txt"


# ============================================================
# CONFIGURATION
# ============================================================

N_SPLITS = 5
RANDOM_STATE = 42

GROUP_COLUMN = "source_video"
TARGET_COLUMN = "target"


# ============================================================
# HELPERS
# ============================================================

def class_distribution(df):
    counts = df[TARGET_COLUMN].value_counts()

    total = len(df)

    lines = []

    for label in ["no_stress", "stress"]:
        count = int(counts.get(label, 0))
        percentage = count / total * 100 if total else 0

        lines.append(
            f"  {label}: {count} ({percentage:.2f}%)"
        )

    return "\n".join(lines)


def main():

    print("=" * 65)
    print("MAS GROUP-BASED TRAIN/TEST SPLIT")
    print("=" * 65)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # 1. LOAD COMBINED DATASET
    # --------------------------------------------------------

    print("\nLoading combined dataset...")

    df = pd.read_csv(
        INPUT_FILE,
        low_memory=False
    )

    required_columns = [
        "dataset_source",
        GROUP_COLUMN,
        TARGET_COLUMN,
        "window_index",
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    # Keep only MAS rows.
    mas = df[
        df["dataset_source"] == "MAS"
    ].copy()

    print(f"MAS windows loaded: {len(mas)}")

    if mas.empty:
        raise ValueError("No MAS rows found.")

    # --------------------------------------------------------
    # 2. VALIDATE DATA
    # --------------------------------------------------------

    if mas[GROUP_COLUMN].isna().any():
        raise ValueError(
            "MAS contains missing source_video values."
        )

    if mas[TARGET_COLUMN].isna().any():
        raise ValueError(
            "MAS contains missing target labels."
        )

    valid_labels = {"stress", "no_stress"}

    actual_labels = set(
        mas[TARGET_COLUMN].unique()
    )

    if actual_labels != valid_labels:
        raise ValueError(
            f"Unexpected MAS labels: {actual_labels}"
        )

    print(
        f"Unique source videos: "
        f"{mas[GROUP_COLUMN].nunique()}"
    )

    # --------------------------------------------------------
    # 3. GROUP-BASED STRATIFIED SPLIT
    # --------------------------------------------------------

    print("\nCreating group-based split...")
    print(f"Number of folds: {N_SPLITS}")
    print(f"Random state: {RANDOM_STATE}")

    X_indices = mas.index.to_numpy()
    y = mas[TARGET_COLUMN].to_numpy()
    groups = mas[GROUP_COLUMN].to_numpy()

    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    # Evaluate the five possible folds and select the one
    # closest to 20% of rows while preserving class balance.
    candidates = []

    total_rows = len(mas)
    overall_stress_ratio = (
        (mas[TARGET_COLUMN] == "stress").mean()
    )

    for fold_number, (train_positions, test_positions) in enumerate(
        splitter.split(X_indices, y, groups),
        start=1
    ):

        train_candidate = mas.iloc[train_positions]
        test_candidate = mas.iloc[test_positions]

        test_ratio = len(test_candidate) / total_rows

        test_stress_ratio = (
            test_candidate[TARGET_COLUMN] == "stress"
        ).mean()

        # Lower score is better:
        # 1) test size close to 20%
        # 2) test class ratio close to overall class ratio
        score = (
            abs(test_ratio - 0.20)
            + abs(test_stress_ratio - overall_stress_ratio)
        )

        candidates.append({
            "fold": fold_number,
            "score": score,
            "train_positions": train_positions,
            "test_positions": test_positions,
        })

    selected = min(
        candidates,
        key=lambda item: item["score"]
    )

    train = mas.iloc[
        selected["train_positions"]
    ].copy()

    test = mas.iloc[
        selected["test_positions"]
    ].copy()

    print(f"Selected fold: {selected['fold']}")

    # --------------------------------------------------------
    # 4. CHECK GROUP LEAKAGE
    # --------------------------------------------------------

    train_groups = set(train[GROUP_COLUMN].unique())
    test_groups = set(test[GROUP_COLUMN].unique())

    overlapping_groups = train_groups.intersection(
        test_groups
    )

    if overlapping_groups:
        raise ValueError(
            "DATA LEAKAGE: source_video groups overlap "
            f"between train and test: {overlapping_groups}"
        )

    # --------------------------------------------------------
    # 5. CHECK CLASS DISTRIBUTION
    # --------------------------------------------------------

    if set(train[TARGET_COLUMN].unique()) != valid_labels:
        raise ValueError(
            "Train set does not contain both classes."
        )

    if set(test[TARGET_COLUMN].unique()) != valid_labels:
        raise ValueError(
            "Test set does not contain both classes."
        )

    # --------------------------------------------------------
    # 6. SAVE SPLITS
    # --------------------------------------------------------

    train.to_csv(
        TRAIN_FILE,
        index=False,
        encoding="utf-8"
    )

    test.to_csv(
        TEST_FILE,
        index=False,
        encoding="utf-8"
    )

    # --------------------------------------------------------
    # 7. GENERATE REPORT
    # --------------------------------------------------------

    train_ratio = len(train) / len(mas) * 100
    test_ratio = len(test) / len(mas) * 100

    report_lines = [
        "=" * 65,
        "MAS GROUP-BASED TRAIN/TEST SPLIT REPORT",
        "=" * 65,
        "",
        "CONFIGURATION",
        "-" * 65,
        f"Method: StratifiedGroupKFold",
        f"Number of folds: {N_SPLITS}",
        f"Random state: {RANDOM_STATE}",
        f"Selected fold: {selected['fold']}",
        f"Group column: {GROUP_COLUMN}",
        f"Target column: {TARGET_COLUMN}",
        "",
        "DATASET SIZE",
        "-" * 65,
        f"Total MAS windows: {len(mas)}",
        f"Total source videos: {mas[GROUP_COLUMN].nunique()}",
        "",
        "TRAIN SET",
        "-" * 65,
        f"Rows: {len(train)} ({train_ratio:.2f}%)",
        f"Unique source videos: {train[GROUP_COLUMN].nunique()}",
        class_distribution(train),
        "",
        "TEST SET",
        "-" * 65,
        f"Rows: {len(test)} ({test_ratio:.2f}%)",
        f"Unique source videos: {test[GROUP_COLUMN].nunique()}",
        class_distribution(test),
        "",
        "GROUP LEAKAGE CHECK",
        "-" * 65,
        f"Overlapping source videos: {len(overlapping_groups)}",
        f"Group separation: {'PASS' if not overlapping_groups else 'FAIL'}",
        "",
        "OUTPUT FILES",
        "-" * 65,
        f"Train: {TRAIN_FILE}",
        f"Test: {TEST_FILE}",
        "",
        "STATUS: SUCCESS",
        "=" * 65,
    ]

    REPORT_FILE.write_text(
        "\n".join(report_lines),
        encoding="utf-8"
    )

    # --------------------------------------------------------
    # 8. TERMINAL SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("MAS GROUP SPLIT COMPLETED")
    print("=" * 65)

    print(f"Total windows: {len(mas)}")

    print(
        f"\nTrain: {len(train)} rows "
        f"({train_ratio:.2f}%)"
    )
    print(f"Train videos: {train[GROUP_COLUMN].nunique()}")
    print(class_distribution(train))

    print(
        f"\nTest: {len(test)} rows "
        f"({test_ratio:.2f}%)"
    )
    print(f"Test videos: {test[GROUP_COLUMN].nunique()}")
    print(class_distribution(test))

    print(
        f"\nOverlapping source videos: "
        f"{len(overlapping_groups)}"
    )

    print("\nSaved files:")
    print(TRAIN_FILE)
    print(TEST_FILE)
    print(REPORT_FILE)

    print("=" * 65)


if __name__ == "__main__":
    main()
