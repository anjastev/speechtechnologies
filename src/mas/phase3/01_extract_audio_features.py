
import numpy as np
import pandas as pd
import librosa

from pathlib import Path
from tqdm import tqdm

# --------------------------------------------------
# PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[3]

METADATA_PATH = ROOT / "data/processed/MAS/mas_audio_metadata.csv"
CLIPS_DIR = ROOT / "data/raw/MAS/clips"

OUTPUT_DIR = ROOT / "data/processed/MAS"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = OUTPUT_DIR / "mas_audio_features.csv"

# --------------------------------------------------
# AUDIO CONFIGURATION
# --------------------------------------------------

SAMPLE_RATE = 16000
N_MFCC = 13
N_CHROMA = 12
HOP_LENGTH = 256
FRAME_LENGTH = 1024

# --------------------------------------------------
# FEATURE EXTRACTION
# --------------------------------------------------

def extract_features(audio_path):

    y, sr = librosa.load(
        audio_path,
        sr=SAMPLE_RATE,
        mono=True
    )

    if len(y) == 0:
        raise ValueError("Empty audio file")

    features = {}

    # 1. MFCC
    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=N_MFCC,
        n_fft=FRAME_LENGTH,
        hop_length=HOP_LENGTH
    )

    for i in range(N_MFCC):
        features[f"mfcc_{i+1}_mean"] = float(np.mean(mfcc[i]))
        features[f"mfcc_{i+1}_std"] = float(np.std(mfcc[i]))

    # 2. CHROMA
    chroma = librosa.feature.chroma_stft(
        y=y,
        sr=sr,
        n_fft=FRAME_LENGTH,
        hop_length=HOP_LENGTH
    )

    for i in range(N_CHROMA):
        features[f"chroma_{i+1}_mean"] = float(np.mean(chroma[i]))
        features[f"chroma_{i+1}_std"] = float(np.std(chroma[i]))

    # 3. ZERO CROSSING RATE
    zcr = librosa.feature.zero_crossing_rate(
        y,
        frame_length=FRAME_LENGTH,
        hop_length=HOP_LENGTH
    )[0]

    features["zcr_mean"] = float(np.mean(zcr))
    features["zcr_std"] = float(np.std(zcr))

    # 4. RMS ENERGY
    rms = librosa.feature.rms(
        y=y,
        frame_length=FRAME_LENGTH,
        hop_length=HOP_LENGTH
    )[0]

    features["rms_mean"] = float(np.mean(rms))
    features["rms_std"] = float(np.std(rms))

    # 5. SPECTRAL CENTROID
    centroid = librosa.feature.spectral_centroid(
        y=y,
        sr=sr,
        n_fft=FRAME_LENGTH,
        hop_length=HOP_LENGTH
    )[0]

    features["centroid_mean"] = float(np.mean(centroid))
    features["centroid_std"] = float(np.std(centroid))

    # 6. SPECTRAL BANDWIDTH
    bandwidth = librosa.feature.spectral_bandwidth(
        y=y,
        sr=sr,
        n_fft=FRAME_LENGTH,
        hop_length=HOP_LENGTH
    )[0]

    features["bandwidth_mean"] = float(np.mean(bandwidth))
    features["bandwidth_std"] = float(np.std(bandwidth))

    # 7. SPECTRAL ROLLOFF
    rolloff = librosa.feature.spectral_rolloff(
        y=y,
        sr=sr,
        n_fft=FRAME_LENGTH,
        hop_length=HOP_LENGTH
    )[0]

    features["rolloff_mean"] = float(np.mean(rolloff))
    features["rolloff_std"] = float(np.std(rolloff))

    # 8. FUNDAMENTAL FREQUENCY (F0)
    f0, voiced_flag, voiced_probs = librosa.pyin(
        y,
        fmin=65,
        fmax=400,
        sr=sr,
        frame_length=FRAME_LENGTH,
        hop_length=HOP_LENGTH
    )

    valid_f0 = f0[~np.isnan(f0)]

    if len(valid_f0) > 0:
        features["f0_median"] = float(np.median(valid_f0))
        features["f0_std"] = float(np.std(valid_f0))
    else:
        features["f0_median"] = 0.0
        features["f0_std"] = 0.0

    features["voiced_ratio"] = float(np.mean(voiced_flag))

    return features


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("=" * 55)
    print("MAS AUDIO FEATURE EXTRACTION")
    print("=" * 55)

    metadata = pd.read_csv(METADATA_PATH)

    results = []
    failed = []

    for _, row in tqdm(
        metadata.iterrows(),
        total=len(metadata),
        desc="Extracting features"
    ):

        filename = Path(str(row["filename"])).stem + ".wav"
        audio_path = CLIPS_DIR / filename

        if not audio_path.exists():
            failed.append((filename, "File not found"))
            continue

        try:
            features = extract_features(audio_path)

            # Keep clip information and target label
            record = {
                "filename": filename,
                "source_video": row["source_video"],
                "target": row["target"]
            }

            record.update(features)

            results.append(record)

        except Exception as error:
            failed.append((filename, str(error)))

    # Create DataFrame
    features_df = pd.DataFrame(results)

    # Replace infinite values and check missing values
    feature_columns = [
        column for column in features_df.columns
        if column not in ["filename", "source_video", "target"]
    ]

    features_df[feature_columns] = (
        features_df[feature_columns]
        .replace([np.inf, -np.inf], np.nan)
    )

    features_df[feature_columns] = (
        features_df[feature_columns].fillna(0)
    )

    # Save CSV
    features_df.to_csv(
        OUTPUT_PATH,
        index=False,
        encoding="utf-8-sig"
    )

    # Summary
    print("\n" + "=" * 55)
    print("FEATURE EXTRACTION SUMMARY")
    print("=" * 55)

    print(f"Total metadata records: {len(metadata)}")
    print(f"Successfully processed: {len(results)}")
    print(f"Failed files: {len(failed)}")
    print(f"Number of features: {len(feature_columns)}")

    print(f"\nOutput saved to: {OUTPUT_PATH}")

    if failed:
        failed_path = OUTPUT_DIR / "feature_extraction_errors.csv"

        pd.DataFrame(
            failed,
            columns=["filename", "error"]
        ).to_csv(
            failed_path,
            index=False,
            encoding="utf-8-sig"
        )

        print(f"Errors saved to: {failed_path}")

    print("\nFeature columns:")
    for column in feature_columns:
        print(column)


if __name__ == "__main__":
    main()
