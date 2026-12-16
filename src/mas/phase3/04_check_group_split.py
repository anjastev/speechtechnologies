
import pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[3]

FEATURES_PATH = ROOT / "data/processed/MAS/mas_audio_features.csv"

df = pd.read_csv(FEATURES_PATH)

X = df.drop(columns=["filename", "source_video", "target"])
y = df["target"]
groups = df["source_video"]

print("=" * 60)
print("GROUP-AWARE DATASET SPLIT")
print("=" * 60)

print(f"Total clips: {len(df)}")
print(f"Unique source videos: {groups.nunique()}")

print("\nFULL DATASET DISTRIBUTION")
print(y.value_counts())
print((y.value_counts(normalize=True) * 100).round(2))

splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y, groups)
)

train_df = df.iloc[train_idx].copy()
test_df = df.iloc[test_idx].copy()

print("\nTRAIN SET")
print(f"Clips: {len(train_df)}")
print(f"Unique videos: {train_df['source_video'].nunique()}")
print(train_df["target"].value_counts())
print((train_df["target"].value_counts(normalize=True) * 100).round(2))

print("\nTEST SET")
print(f"Clips: {len(test_df)}")
print(f"Unique videos: {test_df['source_video'].nunique()}")
print(test_df["target"].value_counts())
print((test_df["target"].value_counts(normalize=True) * 100).round(2))

overlap = set(train_df["source_video"]) & set(test_df["source_video"])

print("\nGROUP LEAKAGE CHECK")
print(f"Videos present in both sets: {len(overlap)}")

if overlap:
    print("ERROR: Group leakage detected!")
else:
    print("PASSED: No source video overlap.")

OUTPUT_DIR = ROOT / "data/processed/MAS/splits"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

train_df.to_csv(OUTPUT_DIR / "train.csv", index=False)
test_df.to_csv(OUTPUT_DIR / "test.csv", index=False)

print("\nSplit files saved successfully.")
