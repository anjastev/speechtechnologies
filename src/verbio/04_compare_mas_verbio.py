
from pathlib import Path
import pandas as pd

# --------------------------------------------------
# PATHS
# --------------------------------------------------

PROCESSED_DIR = Path("data/processed")
VERBIO_PATH = Path(
    "data/processed/VerBIO/verbio_audio_features.csv"
)

REPORT_DIR = Path("reports/verbio")
REPORT_DIR.mkdir(parents=True, exist_ok=True)

REPORT_PATH = REPORT_DIR / "mas_verbio_compatibility.txt"

# --------------------------------------------------
# VERBIO FEATURE COLUMNS
# --------------------------------------------------

VERBIO_FEATURE_PREFIXES = (
    "mfcc_",
    "chroma_",
    "zcr_",
    "rms_",
    "spectral_",
    "f0_",
    "voiced_"
)

# --------------------------------------------------
# HELPERS
# --------------------------------------------------

def get_feature_columns(df):
    """Identify audio feature columns by their names."""

    return [
        col for col in df.columns
        if col.startswith(VERBIO_FEATURE_PREFIXES)
    ]


def inspect_csv(path):
    """Inspect one CSV and return its feature information."""

    try:
        df = pd.read_csv(path, nrows=5)

        feature_columns = get_feature_columns(df)

        numeric_columns = df.select_dtypes(
            include="number"
        ).columns.tolist()

        return {
            "path": path,
            "columns": df.columns.tolist(),
            "feature_columns": feature_columns,
            "numeric_columns": numeric_columns,
            "rows_sample": len(df)
        }

    except Exception as error:
        print(f"Could not inspect {path}: {error}")
        return None


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    if not VERBIO_PATH.exists():
        raise FileNotFoundError(
            f"VerBIO features not found: {VERBIO_PATH}"
        )

    verbio = pd.read_csv(VERBIO_PATH)

    verbio_features = get_feature_columns(verbio)

    if len(verbio_features) != 63:
        raise ValueError(
            f"Expected 63 VerBIO features, found "
            f"{len(verbio_features)}"
        )

    print("=" * 70)
    print("MAS - VERBIO FEATURE COMPATIBILITY CHECK")
    print("=" * 70)

    print(f"VerBIO recordings: {len(verbio)}")
    print(f"VerBIO audio features: {len(verbio_features)}")

    print("\nSearching processed CSV files...")

    csv_files = [
        path for path in PROCESSED_DIR.rglob("*.csv")
        if "VerBIO" not in path.parts
    ]

    candidates = []

    for index, path in enumerate(csv_files, start=1):

        result = inspect_csv(path)

        if result is None:
            continue

        feature_count = len(result["feature_columns"])

        # Keep files that appear to contain extracted features.
        if feature_count > 0 or len(result["numeric_columns"]) >= 20:
            candidates.append(result)

        if index % 20 == 0:
            print(
                f"Inspected {index}/{len(csv_files)} files...",
                flush=True
            )

    # --------------------------------------------------
    # DISPLAY CANDIDATES
    # --------------------------------------------------

    print("\n" + "=" * 70)
    print("POSSIBLE MAS FEATURE FILES")
    print("=" * 70)

    report = [
        "MAS - VERBIO COMPATIBILITY REPORT",
        "=" * 70,
        f"VerBIO recordings: {len(verbio)}",
        f"VerBIO feature count: {len(verbio_features)}",
        "",
        "POSSIBLE MAS FEATURE FILES",
        "-" * 70
    ]

    if not candidates:
        print("No possible MAS feature CSV files found.")
        report.append("No possible MAS feature CSV files found.")

    for index, item in enumerate(
        candidates, start=1
    ):

        path = item["path"]
        features = item["feature_columns"]
        numeric = item["numeric_columns"]

        print(f"\n[{index}] {path}")
        print(f"Feature columns: {len(features)}")
        print(f"Numeric columns: {len(numeric)}")

        report.extend([
            "",
            f"[{index}] {path}",
            f"Feature columns: {len(features)}",
            f"Numeric columns: {len(numeric)}"
        ])

        # Compare exact feature names with VerBIO.
        common = [
            col for col in verbio_features
            if col in features
        ]

        verbio_only = [
            col for col in verbio_features
            if col not in features
        ]

        mas_only = [
            col for col in features
            if col not in verbio_features
        ]

        print(f"Matching feature names: {len(common)}")

        report.append(
            f"Matching feature names: {len(common)}"
        )

        if len(common) == 63 and len(features) == 63:
            print("EXACT FEATURE NAME MATCH")
            report.append("EXACT FEATURE NAME MATCH")
        else:
            print("Feature names do not match completely.")
            report.append("Feature names do not match completely.")

        if verbio_only:
            print("Missing from MAS:")
            print(verbio_only)

            report.append(
                f"Missing from MAS: {verbio_only}"
            )

        if mas_only:
            print("Additional MAS feature columns:")
            print(mas_only)

            report.append(
                f"Additional MAS feature columns: {mas_only}"
            )

        # Save complete feature order.
        report.append(
            f"MAS feature order: {features}"
        )

    # --------------------------------------------------
    # VERBIO FEATURE ORDER
    # --------------------------------------------------

    report.extend([
        "",
        "VERBIO FEATURE ORDER",
        "-" * 70,
        str(verbio_features)
    ])

    # --------------------------------------------------
    # SAVE REPORT
    # --------------------------------------------------

    REPORT_PATH.write_text(
        "\n".join(report),
        encoding="utf-8"
    )

    print("\n" + "=" * 70)
    print("COMPATIBILITY CHECK COMPLETED")
    print("=" * 70)

    print(f"CSV files inspected: {len(csv_files)}")
    print(f"Possible MAS files: {len(candidates)}")
    print(f"Report saved: {REPORT_PATH}")


if __name__ == "__main__":
    main()
