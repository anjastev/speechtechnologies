
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import torch

from transformers import AutoFeatureExtractor, AutoModel


PROJECT_ROOT = Path(__file__).resolve().parents[2]

METADATA_FILE = (
    PROJECT_ROOT / "data" / "processed" / "TESS" / "tess_metadata.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "data" / "processed" / "TESS" / "wav2vec2"
)

EMBEDDINGS_FILE = OUTPUT_DIR / "embeddings.npy"
OUTPUT_METADATA_FILE = OUTPUT_DIR / "metadata.csv"

MODEL_NAME = "facebook/wav2vec2-base"
SAMPLE_RATE = 16000

SHARED_EMOTIONS = [
    "angry",
    "disgust",
    "fearful",
    "happy",
    "neutral",
    "sad"
]


def extract_embedding(audio_path, feature_extractor, model, device):
    audio, sr = librosa.load(
        audio_path,
        sr=SAMPLE_RATE,
        mono=True
    )

    inputs = feature_extractor(
        audio,
        sampling_rate=SAMPLE_RATE,
        return_tensors="pt"
    )

    input_values = inputs.input_values.to(device)

    with torch.no_grad():
        outputs = model(input_values)

    hidden_states = outputs.last_hidden_state[0]

    mean_pooling = hidden_states.mean(dim=0)
    std_pooling = hidden_states.std(dim=0, unbiased=False)

    embedding = torch.cat(
        [mean_pooling, std_pooling],
        dim=0
    )

    return embedding.cpu().numpy().astype(np.float32)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not METADATA_FILE.exists():
        raise FileNotFoundError(
            f"Metadata file not found: {METADATA_FILE}\n"
            "Run prepare_tess_metadata.py first."
        )

    metadata = pd.read_csv(METADATA_FILE)

    metadata = metadata[
        metadata["emotion"].isin(SHARED_EMOTIONS)
    ].copy()

    metadata = metadata.reset_index(drop=True)

    if metadata.empty:
        raise RuntimeError("No recordings with shared emotion labels found.")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 60)
    print("TESS WAV2VEC2 FEATURE EXTRACTION")
    print("=" * 60)

    print(f"Model: {MODEL_NAME}")
    print(f"Device: {device}")
    print(f"Recordings: {len(metadata)}")

    feature_extractor = AutoFeatureExtractor.from_pretrained(
        MODEL_NAME
    )

    model = AutoModel.from_pretrained(
        MODEL_NAME
    )

    model.to(device)
    model.eval()

    embeddings = []

    for index, row in metadata.iterrows():
        audio_path = Path(row["audio_path"])

        if not audio_path.exists():
            raise FileNotFoundError(
                f"Audio file not found: {audio_path}"
            )

        try:
            embedding = extract_embedding(
                str(audio_path),
                feature_extractor,
                model,
                device
            )

            embeddings.append(embedding)

        except Exception as error:
            raise RuntimeError(
                f"Error processing {audio_path.name}: {error}"
            ) from error

        if (index + 1) % 100 == 0 or index + 1 == len(metadata):
            print(
                f"Processed {index + 1}/{len(metadata)} recordings"
            )

    embeddings = np.vstack(embeddings)

    if embeddings.shape[1] != 1536:
        raise ValueError(
            f"Expected 1536 features, got {embeddings.shape[1]}"
        )

    np.save(EMBEDDINGS_FILE, embeddings)
    metadata.to_csv(OUTPUT_METADATA_FILE, index=False)

    print("\n" + "=" * 60)
    print("EXTRACTION COMPLETED")
    print("=" * 60)

    print(f"Embedding shape: {embeddings.shape}")
    print(f"Metadata shape: {metadata.shape}")

    print("\nEmotion distribution:")
    print(metadata["emotion"].value_counts().sort_index())

    print(f"\nEmbeddings saved to: {EMBEDDINGS_FILE}")
    print(f"Metadata saved to: {OUTPUT_METADATA_FILE}")


if __name__ == "__main__":
    main()
