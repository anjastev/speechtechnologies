
from pathlib import Path

import librosa
import numpy as np
import pandas as pd


SAMPLE_RATE = 16000
WINDOW_SECONDS = 5
WINDOW_SAMPLES = SAMPLE_RATE * WINDOW_SECONDS

N_MFCC = 13
N_CHROMA = 12
N_FFT = 1024
HOP_LENGTH = 256
FRAME_LENGTH = 1024

F0_MIN = 65
F0_MAX = 400


def extract_window_features(audio):
    """Extract the 63 acoustic features from one 5-second window."""

    if len(audio) != WINDOW_SAMPLES:
        raise ValueError(
            f"Expected {WINDOW_SAMPLES} samples, got {len(audio)}."
        )

    audio = np.asarray(audio, dtype=np.float32)

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=SAMPLE_RATE,
        n_mfcc=N_MFCC,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
    )

    chroma = librosa.feature.chroma_stft(
        y=audio,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_chroma=N_CHROMA,
    )

    zcr = librosa.feature.zero_crossing_rate(
        audio,
        frame_length=FRAME_LENGTH,
        hop_length=HOP_LENGTH,
    )

    rms = librosa.feature.rms(
        y=audio,
        frame_length=FRAME_LENGTH,
        hop_length=HOP_LENGTH,
    )

    centroid = librosa.feature.spectral_centroid(
        y=audio,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
    )

    bandwidth = librosa.feature.spectral_bandwidth(
        y=audio,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
    )

    rolloff = librosa.feature.spectral_rolloff(
        y=audio,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
    )

    f0, voiced_flag, voiced_probs = librosa.pyin(
        audio,
        sr=SAMPLE_RATE,
        fmin=F0_MIN,
        fmax=F0_MAX,
        frame_length=FRAME_LENGTH,
        hop_length=HOP_LENGTH,
    )

    features = {}

    for i in range(N_MFCC):
        features[f"mfcc_{i + 1}_mean"] = float(np.mean(mfcc[i]))
        features[f"mfcc_{i + 1}_std"] = float(np.std(mfcc[i]))

    for i in range(N_CHROMA):
        features[f"chroma_{i + 1}_mean"] = float(np.mean(chroma[i]))
        features[f"chroma_{i + 1}_std"] = float(np.std(chroma[i]))

    spectral_features = {
        "zcr": zcr,
        "rms": rms,
        "centroid": centroid,
        "bandwidth": bandwidth,
        "rolloff": rolloff,
    }

    for name, values in spectral_features.items():
        features[f"{name}_mean"] = float(np.mean(values))
        features[f"{name}_std"] = float(np.std(values))

    valid_f0 = f0[np.isfinite(f0)]

    if len(valid_f0) > 0:
        features["f0_median"] = float(np.median(valid_f0))
        features["f0_std"] = float(np.std(valid_f0))
    else:
        features["f0_median"] = 0.0
        features["f0_std"] = 0.0

    features["voiced_ratio"] = float(np.mean(voiced_flag))

    return features


def load_audio_windows(audio_path):
    """Load mono audio at 16 kHz and split it into full 5-second windows."""

    audio, _ = librosa.load(
        str(audio_path),
        sr=SAMPLE_RATE,
        mono=True,
    )

    number_of_windows = len(audio) // WINDOW_SAMPLES

    if number_of_windows == 0:
        raise ValueError(
            "Audio must contain at least 5 seconds of recording."
        )

    windows = []

    for i in range(number_of_windows):
        start = i * WINDOW_SAMPLES
        end = start + WINDOW_SAMPLES
        windows.append(audio[start:end])

    return windows


def extract_audio_features(audio_path, feature_columns):
    """Return a DataFrame with the exact model feature order."""

    windows = load_audio_windows(audio_path)

    rows = [
        extract_window_features(window)
        for window in windows
    ]

    dataframe = pd.DataFrame(rows)

    missing = set(feature_columns) - set(dataframe.columns)

    if missing:
        raise ValueError(
            f"Missing required model features: {sorted(missing)}"
        )

    dataframe = dataframe.loc[:, feature_columns]

    if not np.isfinite(dataframe.to_numpy()).all():
        raise ValueError(
            "Extracted features contain NaN or infinite values."
        )

    return dataframe
