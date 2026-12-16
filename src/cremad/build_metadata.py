
from pathlib import Path
import pandas as pd

# Project directories
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_DIR = PROJECT_ROOT / "data" / "raw" / "CREMA-D"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "CREMA-D"

OUTPUT_FILE = OUTPUT_DIR / "cremad_metadata.csv"

# CREMA-D emotion codes
EMOTION_MAP = {
    "ANG": "angry",
    "DIS": "disgust",
    "FEA": "fearful",
    "HAP": "happy",
    "NEU": "neutral",
    "SAD": "sad"
}


def build_metadata():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    records = []
    invalid_files = []

    wav_files = list(DATASET_DIR.rglob("*.wav"))

    print(f"Found {len(wav_files)} WAV files.")
    print("Building metadata...")

    for file_path in wav_files:
        parts = file_path.stem.split("_")

        # Expected format: Actor_Sentence_Emotion_Level
        if len(parts) != 4:
            invalid_files.append(file_path.name)
            continue

        actor_id, sentence, emotion_code, intensity = parts

        if emotion_code not in EMOTION_MAP:
            invalid_files.append(file_path.name)
            continue

        records.append({
            "file_path": str(file_path.relative_to(PROJECT_ROOT)),
            "filename": file_path.name,
            "actor_id": actor_id,
            "sentence": sentence,
            "emotion_code": emotion_code,
            "emotion": EMOTION_MAP[emotion_code],
            "intensity": intensity
        })

    df = pd.DataFrame(records)

    df.to_csv(OUTPUT_FILE, index=False)

    print("\nCREMA-D METADATA CREATED")
    print("------------------------")
    print("Total recordings:", len(df))
    print("Invalid files:", len(invalid_files))
    print("\nEmotion distribution:")
    print(df["emotion"].value_counts().sort_index())

    print("\nActor distribution:")
    print("Unique actors:", df["actor_id"].nunique())

    print("\nIntensity distribution:")
    print(df["intensity"].value_counts().sort_index())

    print("\nMetadata saved to:")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    build_metadata()
