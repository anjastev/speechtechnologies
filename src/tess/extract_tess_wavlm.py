
from pathlib import Path

import numpy as np
import pandas as pd
import librosa
import torch

from transformers import (
    AutoFeatureExtractor,
    AutoModel,
)


ROOT = Path(__file__).resolve().parents[2]

MODEL_NAME = "microsoft/wavlm-base-plus"

METADATA_PATH = (
    ROOT
    / "data"
    / "processed"
    / "TESS"
    / "tess_metadata.csv"
)

OUTPUT_DIR = (
    ROOT
    / "data"
    / "processed"
    / "TESS"
    / "WavLM_base_plus"
)

EMOTIONS = [
    "angry",
    "disgust",
    "fearful",
    "happy",
    "neutral",
    "sad",
]

DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


def main():

    print("Loading TESS metadata...")

    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Metadata not found: {METADATA_PATH}"
        )

    metadata = pd.read_csv(METADATA_PATH)

    metadata["emotion"] = (
        metadata["emotion"]
        .astype(str)
        .str.lower()
    )

    metadata = metadata[
        metadata["emotion"].isin(EMOTIONS)
    ].reset_index(drop=True)

    print(f"Samples: {len(metadata)}")
    print(f"Device: {DEVICE}")

    print("\nLoading WavLM model...")

    extractor = AutoFeatureExtractor.from_pretrained(
        MODEL_NAME
    )

    model = AutoModel.from_pretrained(
        MODEL_NAME
    ).to(DEVICE)

    model.eval()

    embeddings = []
    kept_rows = []

    for index, row in metadata.iterrows():

        audio_path = Path(
            str(row["audio_path"])
        )

        if not audio_path.is_absolute():
            audio_path = ROOT / audio_path

        if not audio_path.exists():
            raise FileNotFoundError(
                f"Audio file not found: {audio_path}"
            )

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

        # Mean pooling
        mean = hidden.mean(axis=0)

        # Population standard deviation
        std = hidden.std(axis=0)

        # Mean + Std = 1536 features
        vector = np.concatenate([
            mean,
            std,
        ])

        embeddings.append(
            vector.astype(np.float32)
        )

        kept_rows.append(row)

        if (index + 1) % 100 == 0:
            print(
                f"Processed: {index + 1}/{len(metadata)}"
            )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    embeddings_array = np.asarray(
        embeddings,
        dtype=np.float32,
    )

    metadata_output = pd.DataFrame(
        kept_rows
    ).reset_index(drop=True)

    np.save(
        OUTPUT_DIR / "embeddings.npy",
        embeddings_array,
    )

    metadata_output.to_csv(
        OUTPUT_DIR / "metadata.csv",
        index=False,
    )

    print("\n" + "=" * 60)
    print("TESS WAVLM EXTRACTION COMPLETED")
    print("=" * 60)

    print(
        f"Embeddings shape: {embeddings_array.shape}"
    )

    print(
        f"Metadata shape: {metadata_output.shape}"
    )

    print(
        f"Saved to: {OUTPUT_DIR}"
    )


if __name__ == "__main__":
    main()
