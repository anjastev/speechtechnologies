
import json
import joblib
import numpy as np
import pandas as pd
import librosa
import sounddevice as sd

from scipy.io.wavfile import write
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

OUTPUT_DIR = ROOT / "data" / "processed" / "MAS" / "microphone"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

AUDIO_PATH = OUTPUT_DIR / "microphone_test.wav"


# --------------------------------------------------
# AUDIO CONFIGURATION
# --------------------------------------------------

SAMPLE_RATE = 16000
DURATION = 7
FRAME_LENGTH = 1024
HOP_LENGTH = 256


# --------------------------------------------------
# FEATURE EXTRACTION
# --------------------------------------------------

def extract_features(audio_path):

    y, sr = librosa.load(
        audio_path,
        sr=SAMPLE_RATE,
        mono=True
    )

    features = {}

    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=13,
        n_fft=FRAME_LENGTH,
        hop_length=HOP_LENGTH
    )

    for i in range(13):
        features[f"mfcc_{i+1}_mean"] = float(np.mean(mfcc[i]))
        features[f"mfcc_{i+1}_std"] = float(np.std(mfcc[i]))

    chroma = librosa.feature.chroma_stft(
        y=y,
        sr=sr,
        n_fft=FRAME_LENGTH,
        hop_length=HOP_LENGTH
    )

    for i in range(12):
        features[f"chroma_{i+1}_mean"] = float(np.mean(chroma[i]))
        features[f"chroma_{i+1}_std"] = float(np.std(chroma[i]))

    zcr = librosa.feature.zero_crossing_rate(
        y,
        frame_length=FRAME_LENGTH,
        hop_length=HOP_LENGTH
    )[0]

    features["zcr_mean"] = float(np.mean(zcr))
    features["zcr_std"] = float(np.std(zcr))

    rms = librosa.feature.rms(
        y=y,
        frame_length=FRAME_LENGTH,
        hop_length=HOP_LENGTH
    )[0]

    features["rms_mean"] = float(np.mean(rms))
    features["rms_std"] = float(np.std(rms))

    centroid = librosa.feature.spectral_centroid(
        y=y,
        sr=sr,
        n_fft=FRAME_LENGTH,
        hop_length=HOP_LENGTH
    )[0]

    features["centroid_mean"] = float(np.mean(centroid))
    features["centroid_std"] = float(np.std(centroid))

    bandwidth = librosa.feature.spectral_bandwidth(
        y=y,
        sr=sr,
        n_fft=FRAME_LENGTH,
        hop_length=HOP_LENGTH
    )[0]

    features["bandwidth_mean"] = float(np.mean(bandwidth))
    features["bandwidth_std"] = float(np.std(bandwidth))

    rolloff = librosa.feature.spectral_rolloff(
        y=y,
        sr=sr,
        n_fft=FRAME_LENGTH,
        hop_length=HOP_LENGTH
    )[0]

    features["rolloff_mean"] = float(np.mean(rolloff))
    features["rolloff_std"] = float(np.std(rolloff))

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
    print("PHASE 6.3 - MICROPHONE INPUT TEST")
    print("=" * 60)

    # Load model
    print("\nLoading model...")

    model = joblib.load(MODEL_PATH)

    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    feature_columns = metadata["feature_columns"]

    print("Model loaded successfully!")
    print(f"Expected features: {len(feature_columns)}")

    # Record audio
    print(f"\nRecording will start for {DURATION} seconds.")
    input("Press ENTER when you are ready...")

    print("\nRecording... SPEAK NOW!")

    recording = sd.rec(
        int(DURATION * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="int16"
    )

    sd.wait()

    print("Recording finished!")

    # Save WAV
    write(
        str(AUDIO_PATH),
        SAMPLE_RATE,
        recording
    )

    print(f"Audio saved: {AUDIO_PATH}")

    # Check recording
    if np.max(np.abs(recording)) == 0:
        raise ValueError("The microphone recorded silence.")

    # Extract features
    print("\nExtracting audio features...")

    features = extract_features(AUDIO_PATH)

    print(f"Extracted features: {len(features)}")

    # Prepare input
    X = pd.DataFrame(
        [[features[column] for column in feature_columns]],
        columns=feature_columns
    )

    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("Invalid feature values detected.")

    # Predict
    print("\nRunning prediction...")

    prediction = model.predict(X)[0]
    probabilities = model.predict_proba(X)[0]

    probability_map = dict(
        zip(model.classes_, probabilities)
    )

    print("\n" + "=" * 60)
    print("MICROPHONE INFERENCE RESULT")
    print("=" * 60)

    print(f"Predicted class: {prediction}")

    print("\nClass probabilities:")

    for label, probability in probability_map.items():
        print(f"{label}: {probability * 100:.2f}%")

    print("\nMicrophone inference completed successfully!")


if __name__ == "__main__":
    main()
