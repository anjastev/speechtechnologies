
from pathlib import Path
import pandas as pd
import numpy as np


ROOT = Path(__file__).resolve().parents[3]

INPUT_FILE = ROOT / "data/processed/Combined/mas_verbio_combined_5s.csv"

FEATURE_FILE = (
    ROOT
    / "data/processed/VerBIO/regression/"
    / "verbio_regression_feature_columns.txt"
)

OUTPUT_DIR = ROOT / "reports/combined/phase4"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():

    print("=" * 75)
    print("COMBINED DATASET ANALYSIS")
    print("=" * 75)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    if not FEATURE_FILE.exists():
        raise FileNotFoundError(FEATURE_FILE)

    # low_memory=False avoids mixed-type chunk inference warnings.
    df = pd.read_csv(INPUT_FILE, low_memory=False)

    feature_columns = [
        line.strip()
        for line in FEATURE_FILE.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    required_columns = {
        "dataset_source",
        "label_type",
        "stress_label",
        "stress_score",
        "split",
    }

    missing_required = required_columns - set(df.columns)

    if missing_required:
        raise ValueError(
            f"Missing metadata columns: {sorted(missing_required)}"
        )

    missing_features = set(feature_columns) - set(df.columns)

    if missing_features:
        raise ValueError(
            f"Missing feature columns: {sorted(missing_features)}"
        )

    print(f"\nTotal rows: {len(df)}")
    print(f"Total columns: {len(df.columns)}")
    print(f"Expected audio features: {len(feature_columns)}")

    # --------------------------------------------------------
    # DATASET DISTRIBUTION
    # --------------------------------------------------------

    dataset_counts = df["dataset_source"].value_counts(dropna=False)

    print("\nDataset distribution:")
    print(dataset_counts.to_string())

    # --------------------------------------------------------
    # TASK DISTRIBUTION
    # --------------------------------------------------------

    task_counts = df["label_type"].value_counts(dropna=False)

    print("\nTask distribution:")
    print(task_counts.to_string())

    # --------------------------------------------------------
    # SEPARATE DATASETS
    # --------------------------------------------------------

    mas = df[df["dataset_source"] == "MAS"].copy()
    verbio = df[df["dataset_source"] == "VerBIO"].copy()

    print("\nMAS rows:", len(mas))
    print("VerBIO rows:", len(verbio))

    # --------------------------------------------------------
    # FEATURE VALIDATION
    # --------------------------------------------------------

    features = df[feature_columns].apply(
        pd.to_numeric,
        errors="coerce"
    )

    non_numeric_original = [
        col for col in feature_columns
        if not pd.api.types.is_numeric_dtype(df[col])
    ]

    missing_by_feature = features.isna().sum()
    infinite_by_feature = np.isinf(features).sum()

    print("\nFeature validation:")
    print("Feature count:", len(feature_columns))
    print("Original non-numeric feature columns:", len(non_numeric_original))
    print("Missing feature values:", int(missing_by_feature.sum()))
    print("Infinite feature values:", int(infinite_by_feature.sum()))

    # Validate features separately by dataset.
    mas_features = features.loc[mas.index]
    verbio_features = features.loc[verbio.index]

    print("\nMAS feature missing values:", int(mas_features.isna().sum().sum()))
    print(
        "VerBIO feature missing values:",
        int(verbio_features.isna().sum().sum())
    )

    # --------------------------------------------------------
    # LABEL DISTRIBUTIONS
    # --------------------------------------------------------

    print("\nMAS stress label distribution:")
    print(mas["stress_label"].value_counts(dropna=False).to_string())

    verbio_scores = pd.to_numeric(
        verbio["stress_score"],
        errors="coerce"
    )

    print("\nVerBIO stress score statistics:")
    print(verbio_scores.describe().to_string())

    # --------------------------------------------------------
    # LABEL CONSISTENCY
    # --------------------------------------------------------

    mas_invalid = mas[
        mas["stress_label"].isna()
        | mas["stress_score"].notna()
    ]

    verbio_invalid = verbio[
        verbio["stress_score"].isna()
        | verbio["stress_label"].notna()
    ]

    outside_range = verbio_scores[
        (verbio_scores < 0) | (verbio_scores > 1)
    ]

    print("\nLabel consistency:")
    print("MAS inconsistent rows:", len(mas_invalid))
    print("VerBIO inconsistent rows:", len(verbio_invalid))
    print("VerBIO scores outside [0,1]:", len(outside_range))

    # --------------------------------------------------------
    # SPLIT DISTRIBUTION
    # --------------------------------------------------------

    print("\nSplit distribution:")
    split_table = pd.crosstab(
        df["dataset_source"],
        df["split"],
        dropna=False
    )
    print(split_table.to_string())

    # --------------------------------------------------------
    # DUPLICATES
    # --------------------------------------------------------

    duplicate_rows = int(df.duplicated().sum())

    print("\nDuplicate complete rows:", duplicate_rows)

    # --------------------------------------------------------
    # SAVE FEATURE VALIDATION
    # --------------------------------------------------------

    feature_report = pd.DataFrame({
        "feature": feature_columns,
        "missing_total": missing_by_feature.values,
        "missing_mas": mas_features.isna().sum().values,
        "missing_verbio": verbio_features.isna().sum().values,
        "infinite_total": infinite_by_feature.values,
    })

    feature_report.to_csv(
        OUTPUT_DIR / "combined_feature_validation.csv",
        index=False
    )

    dataset_report = dataset_counts.rename_axis(
        "dataset_source"
    ).reset_index(name="rows")

    dataset_report.to_csv(
        OUTPUT_DIR / "combined_dataset_distribution.csv",
        index=False
    )

    split_table.to_csv(
        OUTPUT_DIR / "combined_split_distribution.csv"
    )

    # --------------------------------------------------------
    # FINAL REPORT
    # --------------------------------------------------------

    report = [
        "COMBINED DATASET ANALYSIS",
        "=" * 75,
        f"Total rows: {len(df)}",
        f"Total columns: {len(df.columns)}",
        f"Audio feature count: {len(feature_columns)}",
        f"Original non-numeric feature columns: {len(non_numeric_original)}",
        f"Missing feature values: {int(missing_by_feature.sum())}",
        f"Infinite feature values: {int(infinite_by_feature.sum())}",
        f"Duplicate complete rows: {duplicate_rows}",
        f"MAS rows: {len(mas)}",
        f"VerBIO rows: {len(verbio)}",
        f"MAS inconsistent rows: {len(mas_invalid)}",
        f"VerBIO inconsistent rows: {len(verbio_invalid)}",
        f"VerBIO scores outside [0,1]: {len(outside_range)}",
        "",
        "METHODOLOGICAL NOTE",
        "MAS binary labels and VerBIO continuous scores remain separate.",
        "The 63 shared audio features are used as the common input representation.",
        "A shared representation with separate task-specific output heads may be explored.",
        "Dataset-specific split information must be preserved.",
    ]

    report_path = (
        OUTPUT_DIR / "combined_dataset_analysis_report.txt"
    )

    report_path.write_text(
        "\n".join(report),
        encoding="utf-8"
    )

    print("\nReports saved:")
    print(OUTPUT_DIR / "combined_dataset_distribution.csv")
    print(OUTPUT_DIR / "combined_feature_validation.csv")
    print(OUTPUT_DIR / "combined_split_distribution.csv")
    print(report_path)

    print("\nAnalysis completed.")


if __name__ == "__main__":
    main()
