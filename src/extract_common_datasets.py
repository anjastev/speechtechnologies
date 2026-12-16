
from pathlib import Path
import sys

import pandas as pd
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from common_features import extract_common_features


DATASETS = {
    "RAVDESS": {
        "metadata": PROJECT_ROOT / "data/processed/RAVDESS/ravdess_metadata.csv",
        "output": PROJECT_ROOT / "data/processed/RAVDESS/common_features.csv",
        "path_column": "audio_path",
    },
    "CREMA-D": {
        "metadata": PROJECT_ROOT / "data/processed/CREMA-D/cremad_metadata.csv",
        "output": PROJECT_ROOT / "data/processed/CREMA-D/common_features.csv",
        "path_column": "file_path",
    },
}


def process_dataset(name, config):
    metadata = pd.read_csv(config["metadata"])
    rows = []
    errors = []

    print(f"\nProcessing {name}: {len(metadata)} recordings")

    for _, record in tqdm(metadata.iterrows(), total=len(metadata)):
        audio_path = Path(record[config["path_column"]])

        if not audio_path.is_absolute():
            audio_path = PROJECT_ROOT / audio_path

        try:
            features = extract_common_features(audio_path)
            row = record.to_dict()
            row.update(features)
            rows.append(row)

        except Exception as error:
            errors.append({
                "file": str(audio_path),
                "error": str(error)
            })

    result = pd.DataFrame(rows)
    result.to_csv(config["output"], index=False)

    print(f"\n{name} completed")
    print("Successful:", len(result))
    print("Errors:", len(errors))
    print("Output:", config["output"])

    if errors:
        error_file = config["output"].with_name(
            config["output"].stem + "_errors.csv"
        )
        pd.DataFrame(errors).to_csv(error_file, index=False)
        print("Error report:", error_file)


if __name__ == "__main__":
    for name, config in DATASETS.items():
        process_dataset(name, config)
