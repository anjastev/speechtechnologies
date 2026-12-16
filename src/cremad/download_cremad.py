
from pathlib import Path
from huggingface_hub import snapshot_download

# Project directories
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = PROJECT_ROOT / "data" / "raw" / "CREMA-D"

def download_cremad():
    DATASET_DIR.mkdir(parents=True, exist_ok=True)

    print("Starting CREMA-D download...")
    print("Destination:", DATASET_DIR)

    snapshot_download(
        repo_id="silky1708/CREMA-D",
        repo_type="dataset",
        local_dir=str(DATASET_DIR),
        allow_patterns=["CREMA_D/**/*.wav"]
    )

    wav_files = list(DATASET_DIR.rglob("*.wav"))

    print("\nDownload completed!")
    print("Total WAV recordings:", len(wav_files))

    if len(wav_files) == 7442:
        print("Dataset download verified successfully!")
    else:
        print("WARNING: Expected 7442 recordings.")

if __name__ == "__main__":
    download_cremad()
