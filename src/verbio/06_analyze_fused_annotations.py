
from pathlib import Path
import pandas as pd
import numpy as np

# ============================================================
# PATHS
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

ANNOTATION_DIR = ROOT_DIR / "data" / "raw" / "VerBIO"
REPORT_DIR = ROOT_DIR / "reports" / "verbio"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_CSV = REPORT_DIR / "verbio_fused_analysis.csv"
OUTPUT_TXT = REPORT_DIR / "verbio_fused_analysis.txt"

REQUIRED_COLUMNS = [
    "Time (s)", "R1", "R2", "R4", "R5", "Fused"
]

RATER_COLUMNS = ["R1", "R2", "R4", "R5"]


# ============================================================
# LOAD ANNOTATIONS
# ============================================================

def load_annotations():
    files = sorted(ANNOTATION_DIR.rglob("*_annotation.csv"))

    if not files:
        raise FileNotFoundError(
            f"No annotation CSV files found in: {ANNOTATION_DIR}"
        )

    frames = []
    errors = []

    for file in files:
        try:
            df = pd.read_csv(file)

            missing = [
                col for col in REQUIRED_COLUMNS
                if col not in df.columns
            ]

            if missing:
                errors.append(
                    f"{file.name}: missing columns {missing}"
                )
                continue

            df = df[REQUIRED_COLUMNS].copy()

            for col in REQUIRED_COLUMNS:
                df[col] = pd.to_numeric(
                    df[col], errors="coerce"
                )

            df["annotation_file"] = file.name
            df["session"] = file.parent.parent.name
            df["participant"] = file.name.split("_")[1]

            frames.append(df)

        except Exception as exc:
            errors.append(f"{file.name}: {exc}")

    if not frames:
        raise ValueError("No valid annotation files were loaded.")

    data = pd.concat(frames, ignore_index=True)

    return data, len(files), errors


# ============================================================
# ANALYSIS
# ============================================================

def analyze(data):
    report = []

    report.append("=" * 65)
    report.append("VERBIO - FUSED ANNOTATION ANALYSIS")
    report.append("=" * 65)

    report.append(f"\nAnnotation files: {data['annotation_file'].nunique()}")
    report.append(f"Total annotation rows: {len(data)}")

    # --------------------------------------------------------
    # Missing values
    # --------------------------------------------------------

    report.append("\n1. MISSING VALUES")
    report.append("-" * 65)

    report.append(data[REQUIRED_COLUMNS].isna().sum().to_string())

    # --------------------------------------------------------
    # Value ranges
    # --------------------------------------------------------

    report.append("\n2. VALUE RANGES")
    report.append("-" * 65)

    report.append(
        data[["R1", "R2", "R4", "R5", "Fused"]]
        .describe()
        .round(4)
        .to_string()
    )

    # --------------------------------------------------------
    # Expected scale validation
    # --------------------------------------------------------

    report.append("\n3. SCALE VALIDATION")
    report.append("-" * 65)

    expected_values = {0.0, 0.25, 0.5, 0.75, 1.0}

    for col in ["R1", "R2", "R4", "R5", "Fused"]:
        values = data[col].dropna()

        unique_values = sorted(values.unique())
        unexpected = [
            value for value in unique_values
            if not any(
                np.isclose(value, expected)
                for expected in expected_values
            )
        ]

        report.append(f"\n{col}:")
        report.append(f"Unique values: {unique_values[:20]}")

        if unexpected:
            report.append(
                f"Values outside expected scale: {unexpected[:20]}"
            )
        else:
            report.append("All values match the documented scale.")

    # --------------------------------------------------------
    # Fused distribution
    # --------------------------------------------------------

    report.append("\n4. FUSED DISTRIBUTION")
    report.append("-" * 65)

    fused_distribution = (
        data["Fused"]
        .value_counts()
        .sort_index()
    )

    report.append(
        fused_distribution.to_string()
    )

    # --------------------------------------------------------
    # Correlation with individual raters
    # --------------------------------------------------------

    report.append("\n5. CORRELATION WITH FUSED")
    report.append("-" * 65)

    correlation = data[
        RATER_COLUMNS + ["Fused"]
    ].corr(method="pearson")

    report.append(
        correlation.round(4).to_string()
    )

    # --------------------------------------------------------
    # Difference between raters and Fused
    # --------------------------------------------------------

    report.append("\n6. RATER-FUSED DIFFERENCES")
    report.append("-" * 65)

    for col in RATER_COLUMNS:
        valid = data[[col, "Fused"]].dropna()

        difference = valid[col] - valid["Fused"]

        report.append(
            f"{col}: "
            f"MAE={difference.abs().mean():.4f}, "
            f"Mean difference={difference.mean():.4f}, "
            f"Rows={len(valid)}"
        )

    # --------------------------------------------------------
    # Statistics per annotation file
    # --------------------------------------------------------

    report.append("\n7. FUSED STATISTICS PER RECORDING")
    report.append("-" * 65)

    per_recording = (
        data.groupby(
            ["session", "participant", "annotation_file"],
            dropna=False
        )
        .agg(
            rows=("Fused", "count"),
            fused_mean=("Fused", "mean"),
            fused_std=("Fused", "std"),
            fused_min=("Fused", "min"),
            fused_max=("Fused", "max")
        )
        .reset_index()
    )

    report.append(
        per_recording.head(15)
        .round(4)
        .to_string(index=False)
    )

    per_recording.to_csv(
        OUTPUT_CSV,
        index=False
    )

    return "\n".join(report)


# ============================================================
# MAIN
# ============================================================

def main():
    print("Loading VerBIO annotations...")

    data, total_files, errors = load_annotations()

    print(f"Found annotation files: {total_files}")
    print(f"Loaded rows: {len(data)}")

    print("Analyzing Fused ratings...")

    report = analyze(data)

    with open(OUTPUT_TXT, "w", encoding="utf-8") as file:
        file.write(report)

        if errors:
            file.write("\n\nLOADING ERRORS\n")
            file.write("=" * 65 + "\n")
            file.write("\n".join(errors))

    print("\n" + report)

    print("\nAnalysis completed.")
    print(f"CSV report: {OUTPUT_CSV}")
    print(f"TXT report: {OUTPUT_TXT}")

    if errors:
        print(f"Warnings/errors: {len(errors)}")
        print(f"Check: {OUTPUT_TXT}")


if __name__ == "__main__":
    main()
