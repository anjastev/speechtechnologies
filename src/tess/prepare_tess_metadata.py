
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = PROJECT_ROOT / "data" / "raw" / "TESS"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "TESS"
OUTPUT_FILE = OUTPUT_DIR / "tess_metadata.csv"

EMOTION_MAP = {
    "angry": "angry",
    "disgust": "disgust",
    "fear": "fearful",
    "happy": "happy",
    "neutral": "neutral",
    "sad": "sad",
    "ps": "ps"
}


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not RAW_DIR.exists():
        raise FileNotFoundError(f"TESS raw directory not found: {RAW_DIR}")

    records = []

    wav_files = sorted(RAW_DIR.glob("*.wav"))

    for audio_path in wav_files:
        parts = audio_path.stem.lower().split("_")

        if len(parts) < 3:
            print(f"Skipping unexpected filename: {audio_path.name}")
            continue

        speaker_id = parts[0]
        original_emotion = parts[-1]

        if original_emotion not in EMOTION_MAP:
            print(f"Unknown emotion: {audio_path.name}")
            continue

        records.append({
            "filename": audio_path.name,
            "emotion": EMOTION_MAP[original_emotion],
            "original_emotion": original_emotion,
            "speaker_id": speaker_id,
            "audio_path": str(audio_path.resolve())
        })

    metadata = pd.DataFrame(records)

    if metadata.empty:
        raise RuntimeError("No valid TESS WAV files were found.")

    metadata = metadata.sort_values("filename").reset_index(drop=True)

    metadata.to_csv(OUTPUT_FILE, index=False)

    print("=" * 55)
    print("TESS METADATA")
    print("=" * 55)

    print(f"Total recordings: {len(metadata)}")
    print(f"Unique speakers: {metadata['speaker_id'].nunique()}")

    print("\nEmotion distribution:")
    print(metadata["emotion"].value_counts().sort_index())

    print("\nOriginal emotion distribution:")
    print(metadata["original_emotion"].value_counts().sort_index())

    print(f"\nMetadata saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
