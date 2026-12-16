
import pandas as pd

from config import (
    DATASET_DIR,
    PROCESSED_DIR,
    METADATA_PATH,
    PROJECT_ROOT,
    EMOTIONS
)


def parse_filename(path):

    parts = path.stem.split("-")

    if len(parts) != 7:
        raise ValueError(f"Invalid filename: {path.name}")

    modality, channel, emotion, intensity, statement, repetition, actor = parts

    # Keep only audio-only speech recordings
    if modality != "03" or channel != "01":
        return None

    if emotion not in EMOTIONS:
        raise ValueError(f"Unknown emotion: {path.name}")

    actor_id = int(actor)

    return {
        "filename": path.name,
        "audio_path": str(path.relative_to(PROJECT_ROOT)),
        "emotion_code": emotion,
        "emotion": EMOTIONS[emotion],
        "intensity": "normal" if intensity == "01" else "strong",
        "statement": int(statement),
        "repetition": int(repetition),
        "actor_id": actor_id,
        "gender": "male" if actor_id % 2 == 1 else "female"
    }


def main():

    rows = []

    for path in sorted(DATASET_DIR.rglob("*.wav")):

        result = parse_filename(path)

        if result is not None:
            rows.append(result)

    df = pd.DataFrame(rows)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    df.to_csv(METADATA_PATH, index=False)

    print("Metadata created successfully!")
    print("Total recordings:", len(df))

    print("\nEmotion distribution:")
    print(df["emotion"].value_counts())

    print("\nActor distribution:")
    print(df["actor_id"].value_counts().sort_index())


if __name__ == "__main__":
    main()
