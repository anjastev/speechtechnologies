from pathlib import Path

import numpy as np
import pandas as pd
import torch
import librosa

from transformers import (
    AutoFeatureExtractor,
    AutoModel,
)

from experiment_utils import (
    ROOT,
    RAVDESS_DIR,
    CREMAD_DIR,
    COMBINED_DIR,
    LABELS,
)


MODEL_NAME = "facebook/wav2vec2-base"

RAW_DIRS = {
    "RAVDESS": ROOT / "data" / "raw" / "RAVDESS",
    "CREMA-D": ROOT / "data" / "raw" / "CREMA-D",
}

DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


def build_audio_index(root):
    if not root.exists():
        raise FileNotFoundError(
            f"Не постои директориумот: {root}"
        )

    return {
        path.name: path
        for path in root.rglob("*.wav")
    }


def extract_pooling(hidden):
    mean = hidden.mean(axis=0)
    std = hidden.std(axis=0)

    # Mean pooling: 768 features
    mean_features = mean

    # Mean + Std: 1536 features
    mean_std_features = np.concatenate([
        mean,
        std,
    ])

    # Temporal pooling:
    # аудиото се дели на 3 временски сегменти.
    segments = np.array_split(
        hidden,
        3,
        axis=0,
    )

    temporal_features = []

    for segment in segments:
        segment_mean = segment.mean(axis=0)
        segment_std = segment.std(axis=0)

        temporal_features.extend([
            segment_mean,
            segment_std,
        ])

    temporal_features = np.concatenate(
        temporal_features
    )

    return (
        mean_features,
        mean_std_features,
        temporal_features,
    )


def main():
    print("Вчитување на Wav2Vec2...")

    extractor = AutoFeatureExtractor.from_pretrained(
        MODEL_NAME
    )

    model = AutoModel.from_pretrained(
        MODEL_NAME
    ).to(DEVICE)

    model.eval()

    output_root = (
        COMBINED_DIR
        / "embedding_variants"
    )

    output_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    datasets = [
        ("RAVDESS", RAVDESS_DIR),
        ("CREMA-D", CREMAD_DIR),
    ]

    for dataset_name, processed_dir in datasets:

        print(f"\nDataset: {dataset_name}")

        metadata = pd.read_csv(
            processed_dir / "metadata.csv"
        )

        metadata = metadata[
            metadata["emotion"]
            .astype(str)
            .str.lower()
            .isin(LABELS)
        ].reset_index(drop=True)

        audio_index = build_audio_index(
            RAW_DIRS[dataset_name]
        )

        mean_rows = []
        mean_std_rows = []
        temporal_rows = []
        kept_rows = []

        for _, row in metadata.iterrows():

            filename = Path(
                str(row["filename"])
            ).name

            audio_path = audio_index.get(filename)

            if audio_path is None:
                print(
                    f"Не е пронајден: {filename}"
                )
                continue

            audio, _ = librosa.load(
                audio_path,
                sr=16000,
                mono=True,
            )

            inputs = extractor(
                audio,
                sampling_rate=16000,
                return_tensors="pt",
                padding=True,
            )

            inputs = {
                key: value.to(DEVICE)
                for key, value in inputs.items()
            }

            with torch.no_grad():
                hidden = model(
                    **inputs
                ).last_hidden_state[0]

            hidden = hidden.cpu().numpy()

            mean, mean_std, temporal = extract_pooling(
                hidden
            )

            mean_rows.append(mean)
            mean_std_rows.append(mean_std)
            temporal_rows.append(temporal)
            kept_rows.append(row)

            if len(kept_rows) % 100 == 0:
                print(
                    f"Обработени: {len(kept_rows)}"
                )

        dataset_output = (
            output_root / dataset_name
        )

        dataset_output.mkdir(
            parents=True,
            exist_ok=True,
        )

        np.save(
            dataset_output / "mean_768.npy",
            np.asarray(mean_rows, dtype=np.float32),
        )

        np.save(
            dataset_output / "mean_std_1536.npy",
            np.asarray(mean_std_rows, dtype=np.float32),
        )

        np.save(
            dataset_output / "temporal_4608.npy",
            np.asarray(temporal_rows, dtype=np.float32),
        )

        pd.DataFrame(
            kept_rows
        ).to_csv(
            dataset_output / "metadata.csv",
            index=False,
        )

        print(
            f"{dataset_name} завршен. "
            f"Примероци: {len(kept_rows)}"
        )

    print("\nИзвлекувањето е завршено.")
    print(output_root)


if __name__ == "__main__":
    main()