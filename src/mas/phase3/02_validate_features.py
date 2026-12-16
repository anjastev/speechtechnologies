
import numpy as np
import pandas as pd

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

FEATURES_PATH = ROOT / "data/processed/MAS/mas_audio_features.csv"
OUTPUT_DIR = ROOT / "data/processed/MAS/reports/phase3"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(FEATURES_PATH)

metadata_columns = ["filename", "source_video", "target"]
feature_columns = [
    col for col in df.columns
    if col not in metadata_columns
]

print("=" * 55)
print("MAS FEATURE VALIDATION")
print("=" * 55)

print(f"Total records: {len(df)}")
print(f"Total columns: {len(df.columns)}")
print(f"Feature columns: {len(feature_columns)}")

print("\nCLASS DISTRIBUTION")
print(df["target"].value_counts())

print("\nMISSING VALUES")
missing = df[feature_columns].isna().sum()
print(f"Total missing values: {missing.sum()}")

print("\nINFINITE VALUES")
numeric = df[feature_columns].to_numpy(dtype=float)
infinite_count = np.isinf(numeric).sum()
print(f"Total infinite values: {infinite_count}")

print("\nDUPLICATES")
print(f"Duplicate filenames: {df['filename'].duplicated().sum()}")

print("\nSOURCE VIDEOS")
print(f"Unique source videos: {df['source_video'].nunique()}")

print("\nFEATURE STATISTICS")
print(df[feature_columns].describe().T)

# Check constant features
constant_features = [
    col for col in feature_columns
    if df[col].nunique(dropna=False) <= 1
]

print("\nCONSTANT FEATURES")
print(f"Number of constant features: {len(constant_features)}")

for col in constant_features:
    print(col)

# Save report
report_path = OUTPUT_DIR / "feature_validation_report.txt"

with open(report_path, "w", encoding="utf-8") as f:
    f.write("MAS FEATURE VALIDATION REPORT\n")
    f.write("=" * 45 + "\n")
    f.write(f"Records: {len(df)}\n")
    f.write(f"Columns: {len(df.columns)}\n")
    f.write(f"Feature columns: {len(feature_columns)}\n")
    f.write(f"Missing values: {missing.sum()}\n")
    f.write(f"Infinite values: {infinite_count}\n")
    f.write(
        f"Duplicate filenames: "
        f"{df['filename'].duplicated().sum()}\n"
    )
    f.write(
        f"Unique source videos: "
        f"{df['source_video'].nunique()}\n"
    )
    f.write(
        f"Constant features: {len(constant_features)}\n"
    )

    if constant_features:
        f.write("\nConstant feature names:\n")
        for col in constant_features:
            f.write(col + "\n")

    f.write("\nFeature statistics:\n")
    f.write(df[feature_columns].describe().to_string())

print(f"\nReport saved to: {report_path}")

# Basic validation result
if (
    len(df) == 376
    and len(feature_columns) == 63
    and missing.sum() == 0
    and infinite_count == 0
    and df["filename"].duplicated().sum() == 0
):
    print("\nBASIC VALIDATION: PASSED")
else:
    print("\nBASIC VALIDATION: CHECK REQUIRED")
