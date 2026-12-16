
import json
import joblib
import numpy as np
import pandas as pd
import librosa

from pathlib import Path


# --------------------------------------------------
# PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[3]

MODEL_PATH = ROOT / "models" / "mas_stress_logreg_final.joblib"

METADATA_PATH = (
    ROOT / "data" / "processed" / "MAS"
    / "reports" / "phase5" / "final_model_metadata.json"
)

CLIPS_DIR = ROOT / "data" / "raw" / "MAS" / "clips"


# --------------------------------------------------
# AUDIO CONFIGURATION
# Same configuration as training
# --------------------------------------------------

SAMPLE_RATE = 16000
N_MFCC = 13
N_CHROMA = 12
HOP_LENGTH = 256
FRAME_LENGTH = 1024


# --------------------------------------------------
# FEATURE EXTRACTION
# Same logic as Phase 3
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

    # 8. FUNDAMENTAL FREQUENCY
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

    print("=" * 60)
    print("PHASE 6.1 - MODEL INFERENCE TEST")
    print("=" * 60)

    # 1. Load model
    print("\nLoading final model...")

    model = joblib.load(MODEL_PATH)

    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    feature_columns = metadata["feature_columns"]

    print("Model loaded successfully!")
    print(f"Expected features: {len(feature_columns)}")

    # 2. Select one WAV file
    wav_files = sorted(CLIPS_DIR.glob("*.wav"))

    if not wav_files:
        raise FileNotFoundError("No WAV files found in MAS clips folder.")

    audio_path = wav_files[0]

    print("\nSelected audio:")
    print(audio_path.name)

    # 3. Extract features
    print("\nExtracting audio features...")

    features = extract_features(audio_path)

    if len(features) != len(feature_columns):
        raise ValueError(
            f"Expected {len(feature_columns)} features, "
            f"but extracted {len(features)}."
        )

    # 4. Prepare input in exact training order
    X = pd.DataFrame(
        [[features[column] for column in feature_columns]],
        columns=feature_columns
    )

    if X.isnull().any().any():
        raise ValueError("Missing values detected in extracted features.")

    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("Infinite or invalid feature values detected.")

    print(f"Extracted features: {X.shape[1]}")

    # 5. Predict
    print("\nRunning prediction...")

    prediction = model.predict(X)[0]
    probabilities = model.predict_proba(X)[0]

    class_probabilities = dict(
        zip(model.classes_, probabilities)
    )

    confidence = class_probabilities[prediction] * 100

    # 6. Display result
    print("\n" + "=" * 60)
    print("INFERENCE RESULT")
    print("=" * 60)

    print(f"Audio file: {audio_path.name}")
    print(f"Predicted class: {prediction}")
    print(f"Confidence score: {confidence:.2f}%")

    print("\nClass probabilities:")

    for label, probability in class_probabilities.items():
        print(f"{label}: {probability * 100:.2f}%")

    print("\nInference completed successfully!")


if __name__ == "__main__":
    main()
