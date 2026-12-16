from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

LABELS = [
    "angry",
    "disgust",
    "fearful",
    "happy",
    "neutral",
    "sad",
]

RAVDESS_DIR = ROOT / "data" / "processed" / "RAVDESS" / "wav2vec2"
CREMAD_DIR = ROOT / "data" / "processed" / "CREMA-D" / "wav2vec2"

COMBINED_DIR = (
    ROOT / "data" / "processed" / "COMBINED" / "wav2vec2"
)


def load_combined():
    datasets = [
        ("RAVDESS", RAVDESS_DIR),
        ("CREMA-D", CREMAD_DIR),
    ]

    all_embeddings = []
    all_metadata = []

    for dataset_name, folder in datasets:
        embeddings_path = folder / "embeddings.npy"
        metadata_path = folder / "metadata.csv"

        if not embeddings_path.exists():
            raise FileNotFoundError(embeddings_path)

        if not metadata_path.exists():
            raise FileNotFoundError(metadata_path)

        X = np.load(embeddings_path)
        metadata = pd.read_csv(metadata_path)

        if len(X) != len(metadata):
            raise ValueError(
                f"{dataset_name}: бројот на embeddings "
                "не се совпаѓа со metadata."
            )

        required_columns = {
            "filename",
            "emotion",
            "actor_id",
        }

        missing = required_columns - set(metadata.columns)

        if missing:
            raise ValueError(
                f"{dataset_name}: недостасуваат колони: {missing}"
            )

        metadata = metadata.copy()
        metadata["dataset"] = dataset_name

        # Actor ID мора да биде уникатен меѓу datasets.
        metadata["actor_id"] = (
            dataset_name
            + "_"
            + metadata["actor_id"].astype(str)
        )

        mask = (
            metadata["emotion"]
            .astype(str)
            .str.lower()
            .isin(LABELS)
        )

        X = X[mask.to_numpy()]
        metadata = metadata.loc[mask].reset_index(drop=True)

        all_embeddings.append(X)
        all_metadata.append(metadata)

    X_combined = np.vstack(all_embeddings).astype(np.float32)

    metadata_combined = pd.concat(
        all_metadata,
        ignore_index=True
    )

    return X_combined, metadata_combined


def dataset_sample_weights(metadata):
    """
    RAVDESS и CREMA-D добиваат еднаква вкупна тежина.
    Не се бришат примероци.
    """

    counts = metadata["dataset"].value_counts()

    if len(counts) != 2:
        raise ValueError(
            "Очекувани се RAVDESS и CREMA-D."
        )

    total_samples = len(metadata)

    weights_per_dataset = {
        dataset: total_samples / (2 * count)
        for dataset, count in counts.items()
    }

    weights = (
        metadata["dataset"]
        .map(weights_per_dataset)
        .to_numpy(dtype=float)
    )

    return weights


def make_output_dir(experiment_name):
    output_dir = (
        COMBINED_DIR
        / "experiments"
        / experiment_name
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    return output_dir