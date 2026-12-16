
from pathlib import Path

# Main project directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Dataset paths
DATASET_DIR = PROJECT_ROOT / "data" / "raw" / "RAVDESS"

# Output directory
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "RAVDESS"

# Output files
METADATA_PATH = PROCESSED_DIR / "ravdess_metadata.csv"
FEATURES_PATH = PROCESSED_DIR / "ravdess_features.csv"
MODEL_PATH = PROCESSED_DIR / "ravdess_emotion_model.joblib"

# Audio configuration
SAMPLE_RATE = 22050

# RAVDESS emotion labels
EMOTIONS = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised"
}
