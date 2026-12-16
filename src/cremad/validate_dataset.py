
from pathlib import Path
import pandas as pd
import soundfile as sf

PROJECT_ROOT = Path(__file__).resolve().parents[2]

METADATA_FILE = (
    PROJECT_ROOT / "data" / "processed" / "CREMA-D"
    / "cremad_metadata.csv"
)


def validate_dataset():
    df = pd.read_csv(METADATA_FILE)

    valid_files = 0
    invalid_files = []
    sample_rates = {}
    durations = []

    print("Starting CREMA-D validation...")
    print("Total recordings:", len(df))

    for _, row in df.iterrows():
        file_path = PROJECT_ROOT / row["file_path"]

        try:
            info = sf.info(str(file_path))

            valid_files += 1

            sample_rates[info.samplerate] = (
                sample_rates.get(info.samplerate, 0) + 1
            )

            durations.append(info.duration)

        except Exception as error:
            invalid_files.append({
                "filename": row["filename"],
                "error": str(error)
            })

    print("\nCREMA-D VALIDATION RESULTS")
    print("--------------------------")
    print("Valid recordings:", valid_files)
    print("Invalid recordings:", len(invalid_files))

    print("\nSample rate distribution:")
    for rate, count in sorted(sample_rates.items()):
        print(f"{rate} Hz: {count} recordings")

    if durations:
        print("\nDuration statistics:")
        print(f"Minimum: {min(durations):.2f} seconds")
        print(f"Maximum: {max(durations):.2f} seconds")
        print(f"Average: {sum(durations) / len(durations):.2f} seconds")

    if invalid_files:
        print("\nInvalid files:")
        for item in invalid_files[:10]:
            print(item["filename"], item["error"])

    print("\nValidation completed!")


if __name__ == "__main__":
    validate_dataset()
