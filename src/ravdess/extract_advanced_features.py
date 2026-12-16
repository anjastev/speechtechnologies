
from pathlib import Path

import librosa
import numpy as np
import pandas as pd


# --------------------------------------------------
# 1. PATHS AND SETTINGS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

INPUT_CSV = (
    ROOT / "data" / "processed" / "RAVDESS" / "common_features.csv"
)

OUTPUT_DIR = ROOT / "data" / "processed" / "RAVDESS"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ADVANCED_OUTPUT = OUTPUT_DIR / "advanced_features.csv"
EXTENDED_OUTPUT = OUTPUT_DIR / "extended_features.csv"

SAMPLE_RATE = 16000
N_MFCC = 13


# --------------------------------------------------
# 2. ADVANCED FEATURE EXTRACTION
# --------------------------------------------------

def extract_advanced_features(audio_path):

    y, sr = librosa.load(
        audio_path,
        sr=SAMPLE_RATE,
        mono=True
    )

    if len(y) == 0:
        raise ValueError(f"Empty audio file: {audio_path}")

    features = {}

    # MFCC DELTA AND DELTA-DELTA

    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=N_MFCC
    )

    delta = librosa.feature.delta(mfcc)
    delta2 = librosa.feature.delta(mfcc, order=2)

    for i in range(N_MFCC):
        features[f"mfcc_delta_{i+1}_mean"] = float(
            np.mean(delta[i])
        )
        features[f"mfcc_delta_{i+1}_std"] = float(
            np.std(delta[i])
        )

        features[f"mfcc_delta2_{i+1}_mean"] = float(
            np.mean(delta2[i])
        )
        features[f"mfcc_delta2_{i+1}_std"] = float(
            np.std(delta2[i])
        )

    # PITCH / FUNDAMENTAL FREQUENCY (F0)

    f0 = librosa.yin(
        y,
        fmin=65,
        fmax=400,
        sr=sr,
        frame_length=2048,
        hop_length=512
    )

    features["pitch_mean"] = float(np.mean(f0))
    features["pitch_std"] = float(np.std(f0))
    features["pitch_median"] = float(np.median(f0))

    # SPECTRAL CENTROID

    centroid = librosa.feature.spectral_centroid(
        y=y,
        sr=sr
    )[0]

    features["spectral_centroid_mean"] = float(
        np.mean(centroid)
    )
    features["spectral_centroid_std"] = float(
        np.std(centroid)
    )

    # SPECTRAL BANDWIDTH

    bandwidth = librosa.feature.spectral_bandwidth(
        y=y,
        sr=sr
    )[0]

    features["spectral_bandwidth_mean"] = float(
        np.mean(bandwidth)
    )
    features["spectral_bandwidth_std"] = float(
        np.std(bandwidth)
    )

    # SPECTRAL CONTRAST

    contrast = librosa.feature.spectral_contrast(
        y=y,
        sr=sr,
        n_bands=6,
        fmin=100
    )

    for i in range(contrast.shape[0]):
        features[f"spectral_contrast_{i+1}_mean"] = float(
            np.mean(contrast[i])
        )
        features[f"spectral_contrast_{i+1}_std"] = float(
            np.std(contrast[i])
        )

    return features


# --------------------------------------------------
# 3. LOAD DATASET
# --------------------------------------------------

print("Loading RAVDESS metadata and common features...")

df = pd.read_csv(INPUT_CSV)

if "audio_path" not in df.columns:
    raise ValueError("Column 'audio_path' not found in CSV.")

if "filename" not in df.columns:
    raise ValueError("Column 'filename' not found in CSV.")

print(f"Total recordings: {len(df)}")


# --------------------------------------------------
# 4. EXTRACT FEATURES FOR ALL RECORDINGS
# --------------------------------------------------

all_features = []

for index, row in df.iterrows():

    audio_path = Path(row["audio_path"])

    print(
        f"Processing {index + 1}/{len(df)}: "
        f"{audio_path.name}"
    )

    if not audio_path.exists():
        raise FileNotFoundError(
            f"Audio file not found: {audio_path}"
        )

    features = extract_advanced_features(audio_path)

    features["filename"] = row["filename"]

    all_features.append(features)


# --------------------------------------------------
# 5. CREATE ADVANCED FEATURES DATAFRAME
# --------------------------------------------------

advanced_df = pd.DataFrame(all_features)

metadata_columns = [
    "filename"
] + [
    column
    for column in df.columns
    if column not in ["audio_path", "filename"]
    and column not in advanced_df.columns
]

metadata_df = df[metadata_columns].copy()

advanced_df = metadata_df.merge(
    advanced_df,
    on="filename",
    how="inner",
    validate="one_to_one"
)

advanced_df.to_csv(
    ADVANCED_OUTPUT,
    index=False
)


# --------------------------------------------------
# 6. COMBINE COMMON AND ADVANCED FEATURES
# --------------------------------------------------

common_feature_columns = [
    column
    for column in df.columns
    if column.endswith("_mean") or column.endswith("_std")
]

advanced_feature_columns = [
    column
    for column in advanced_df.columns
    if column not in metadata_columns
    and column != "filename"
]

extended_df = df[
    ["filename", "emotion", "actor_id"] + common_feature_columns
].merge(
    advanced_df[
        ["filename"] + advanced_feature_columns
    ],
    on="filename",
    how="inner",
    validate="one_to_one"
)

extended_df.to_csv(
    EXTENDED_OUTPUT,
    index=False
)


# --------------------------------------------------
# 7. VALIDATION
# --------------------------------------------------

print("\n" + "=" * 55)
print("ADVANCED FEATURE EXTRACTION COMPLETED")
print("=" * 55)

print(f"Original recordings: {len(df)}")
print(f"Advanced feature rows: {len(advanced_df)}")
print(f"Extended feature rows: {len(extended_df)}")

print(f"Common features: {len(common_feature_columns)}")
print(f"Advanced features: {len(advanced_feature_columns)}")

print(
    f"Total extended features: "
    f"{len(common_feature_columns) + len(advanced_feature_columns)}"
)

print(
    f"Missing values: "
    f"{extended_df.isna().sum().sum()}"
)

print("\nAdvanced features saved to:")
print(ADVANCED_OUTPUT)

print("\nExtended features saved to:")
print(EXTENDED_OUTPUT)

print("\nExtraction completed successfully!")
