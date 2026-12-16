
from pathlib import Path
import sys
import joblib
import numpy as np
import librosa


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_FILE = (
    PROJECT_ROOT / "data" / "processed" / "CREMA-D"
    / "cremad_emotion_model.joblib"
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
    chroma = librosa.feature.chroma_stft(y=audio, sr=sr)
    features["chroma_mean"] = np.mean(chroma)
    features["chroma_std"] = np.std(chroma)

    # Mel Spectrogram
    mel = librosa.feature.melspectrogram(y=audio, sr=sr)
    features["mel_mean"] = np.mean(mel)
    features["mel_std"] = np.std(mel)

    # Spectral Contrast
    contrast = librosa.feature.spectral_contrast(y=audio, sr=sr)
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


def predict_emotion(file_path):
    model = joblib.load(MODEL_FILE)

    features = extract_audio_features(file_path)

    # Preserve the same feature order used during training
    import pandas as pd
    X = pd.DataFrame([features])

    prediction = model.predict(X)[0]

    print("\nCREMA-D EMOTION PREDICTION")
    print("-------------------------")
    print("Audio file:", Path(file_path).name)
    print("Predicted emotion:", prediction)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python src/cremad/predict.py <audio_file>")
        sys.exit(1)

    audio_file = Path(sys.argv[1])

    if not audio_file.exists():
        print("Audio file not found:", audio_file)
        sys.exit(1)

    predict_emotion(audio_file)
