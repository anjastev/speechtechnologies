
from pathlib import Path
import numpy as np
import pandas as pd
import librosa

PROJECT_ROOT = Path(__file__).resolve().parents[2]

METADATA_FILE = (
    PROJECT_ROOT / "data" / "processed" / "CREMA-D"
    / "cremad_metadata.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT / "data" / "processed" / "CREMA-D"
    / "cremad_features.csv"
)

SAMPLE_RATE = 16000


def extract_audio_features(file_path):
    audio, sr = librosa.load(
        file_path,
        sr=SAMPLE_RATE,
        mono=True
    )

    features = {}

    # MFCC
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=13
    )

    for i in range(13):
        features[f"mfcc_{i + 1}_mean"] = np.mean(mfcc[i])
        features[f"mfcc_{i + 1}_std"] = np.std(mfcc[i])

    # Chroma
    chroma = librosa.feature.chroma_stft(
        y=audio,
        sr=sr
    )

    features["chroma_mean"] = np.mean(chroma)
    features["chroma_std"] = np.std(chroma)

    # Mel Spectrogram
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=sr
    )

    features["mel_mean"] = np.mean(mel)
    features["mel_std"] = np.std(mel)

    # Spectral Contrast
    contrast = librosa.feature.spectral_contrast(
        y=audio,
        sr=sr
    )

    features["contrast_mean"] = np.mean(contrast)
    features["contrast_std"] = np.std(contrast)

    # Zero Crossing Rate
    zcr = librosa.feature.zero_crossing_rate(y=audio)

    features["zcr_mean"] = np.mean(zcr)
    features["zcr_std"] = np.std(zcr)

    # RMS Energy
    rms = librosa.feature.rms(y=audio)

    features["rms_mean"] = np.mean(rms)
    features["rms_std"] = np.std(rms)

    return features


def extract_dataset_features():
    df = pd.read_csv(METADATA_FILE)

    all_features = []
    failed_files = []

    print("Starting CREMA-D feature extraction...")
    print("Total recordings:", len(df))

    for index, row in df.iterrows():

        file_path = PROJECT_ROOT / row["file_path"]

        try:
            features = extract_audio_features(str(file_path))

            features["filename"] = row["filename"]
            features["actor_id"] = row["actor_id"]
            features["emotion"] = row["emotion"]
            features["intensity"] = row["intensity"]

            all_features.append(features)

        except Exception as error:
            failed_files.append(row["filename"])
            print("Error:", row["filename"], error)

        if (index + 1) % 500 == 0:
            print(f"Processed {index + 1}/{len(df)} recordings")

    features_df = pd.DataFrame(all_features)

    features_df.to_csv(OUTPUT_FILE, index=False)

    print("\nFEATURE EXTRACTION COMPLETED")
    print("----------------------------")
    print("Successfully processed:", len(features_df))
    print("Failed recordings:", len(failed_files))
    print("Total features:", len(features_df.columns) - 4)
    print("Saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    extract_dataset_features()
