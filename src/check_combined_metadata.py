
import pandas as pd
from pathlib import Path

folders = {
    "RAVDESS": Path("data/processed/RAVDESS/wav2vec2"),
    "CREMA-D": Path("data/processed/CREMA-D/wav2vec2"),
}

for dataset, folder in folders.items():
    print(f"\n{'=' * 50}")
    print(dataset)
    print("=" * 50)

    metadata = pd.read_csv(folder / "metadata.csv")

    print("Shape:", metadata.shape)
    print("Columns:", metadata.columns.tolist())
    print("\nFirst 5 rows:")
    print(metadata.head().to_string())
