
import numpy as np
import librosa

from config import SAMPLE_RATE


def summarize(name, values, features):

    values = np.asarray(values)

    features[f"{name}_mean"] = float(np.mean(values))
    features[f"{name}_std"] = float(np.std(values))


def extract_features(audio_path):

    y, sr = librosa.load(
        audio_path,
        sr=SAMPLE_RATE,
        mono=True
    )

    if y.size == 0:
        raise ValueError("Empty audio file")

    features = {}

    # MFCC
    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=13
    )

    for i in range(mfcc.shape[0]):
        summarize(f"mfcc_{i+1}", mfcc[i], features)

    # Chroma
    chroma = librosa.feature.chroma_stft(
        y=y,
        sr=sr
    )

    for i in range(chroma.shape[0]):
        summarize(f"chroma_{i+1}", chroma[i], features)

    # Spectral features
    spectral = {
        "rms": librosa.feature.rms(y=y)[0],

        "zero_crossing_rate":
            librosa.feature.zero_crossing_rate(y=y)[0],

        "spectral_centroid":
            librosa.feature.spectral_centroid(y=y, sr=sr)[0],

        "spectral_bandwidth":
            librosa.feature.spectral_bandwidth(y=y, sr=sr)[0],

        "spectral_rolloff":
            librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
    }

    for name, values in spectral.items():
        summarize(name, values, features)

    features["duration_seconds"] = float(
        librosa.get_duration(y=y, sr=sr)
    )

    return features
