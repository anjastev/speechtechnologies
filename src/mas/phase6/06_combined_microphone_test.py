
import sys
import json
import joblib
import numpy as np
import pandas as pd
import sounddevice as sd

from pathlib import Path
from scipy.io.wavfile import write
from importlib.util import spec_from_file_location, module_from_spec


# --------------------------------------------------
# PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[3]

RAVDESS_DIR = ROOT / "src" / "ravdess"
CREMAD_DIR = ROOT / "src" / "cremad"

RAVDESS_MODEL_PATH = (
    ROOT / "data" / "processed" / "RAVDESS"
    / "ravdess_emotion_model.joblib"
)

CREMAD_MODEL_PATH = (
    ROOT / "data" / "processed" / "CREMA-D"
    / "cremad_emotion_model.joblib"
)

MAS_MODEL_PATH = ROOT / "models" / "mas_stress_logreg_final.joblib"

MAS_METADATA_PATH = (
    ROOT / "data" / "processed" / "MAS"
    / "reports" / "phase5" / "final_model_metadata.json"
)

OUTPUT_DIR = ROOT / "data" / "processed" / "MAS" / "microphone"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

AUDIO_PATH = OUTPUT_DIR / "combined_microphone_test.wav"


# --------------------------------------------------
# MICROPHONE CONFIGURATION
# --------------------------------------------------

SAMPLE_RATE = 16000
DURATION = 7


# --------------------------------------------------
# LOAD EXISTING FEATURE EXTRACTORS
# --------------------------------------------------

def load_module(module_name, file_path):

    spec = spec_from_file_location(module_name, file_path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


# RAVDESS extractor
sys.path.insert(0, str(RAVDESS_DIR))

import feature_utils as ravdess_features

sys.path.pop(0)


# CREMA-D extractor
cremad_module = load_module(
    "cremad_predict_module",
    CREMAD_DIR / "predict.py"
)


# MAS extractor
mas_module = load_module(
    "mas_microphone_module",
    ROOT / "src" / "mas" / "phase6" / "03_microphone_test.py"
)


# --------------------------------------------------
# RECORD AUDIO
# --------------------------------------------------

def record_audio():

    print("\n" + "=" * 60)
    print("MICROPHONE RECORDING")
    print("=" * 60)

    print(f"\nRecording for {DURATION} seconds...")
    print("Speak naturally.\n")

    recording = sd.rec(
        int(DURATION * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="int16"
    )

    sd.wait()

    write(
        str(AUDIO_PATH),
        SAMPLE_RATE,
        recording
    )

    print("Recording completed.")
    print("Saved to:", AUDIO_PATH)

    return recording


# --------------------------------------------------
# RAVDESS PREDICTION
# --------------------------------------------------

def predict_ravdess():

    print("\n" + "=" * 60)
    print("1. RAVDESS - EMOTION RECOGNITION")
    print("=" * 60)

    bundle = joblib.load(RAVDESS_MODEL_PATH)

    features = ravdess_features.extract_features(AUDIO_PATH)

    X = pd.DataFrame([features])

    X = X.reindex(
        columns=bundle["feature_columns"],
        fill_value=0
    )

    model = bundle["model"]

    prediction = model.predict(X)[0]
    probabilities = model.predict_proba(X)[0]

    classes = model.named_steps["classifier"].classes_

    ranking = sorted(
        zip(classes, probabilities),
        key=lambda item: item[1],
        reverse=True
    )

    print("Predicted emotion:", prediction)
    print("\nClass probabilities:")

    for label, probability in ranking:
        print(f"{label:12s}: {probability:.2%}")


# --------------------------------------------------
# CREMA-D PREDICTION
# --------------------------------------------------

def predict_cremad():

    print("\n" + "=" * 60)
    print("2. CREMA-D - EMOTION RECOGNITION")
    print("=" * 60)

    model = joblib.load(CREMAD_MODEL_PATH)

    features = cremad_module.extract_audio_features(AUDIO_PATH)

    X = pd.DataFrame([features])

    prediction = model.predict(X)[0]

    print("Predicted emotion:", prediction)
    print("Probability scores: Not available in this model.")


# --------------------------------------------------
# MAS STRESS PREDICTION
# --------------------------------------------------

def predict_mas():

    print("\n" + "=" * 60)
    print("3. MAS - STRESS DETECTION")
    print("=" * 60)

    model = joblib.load(MAS_MODEL_PATH)

    with open(MAS_METADATA_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    feature_columns = metadata["feature_columns"]

    features = mas_module.extract_features(AUDIO_PATH)

    X = pd.DataFrame([features])

    X = X.reindex(
        columns=feature_columns,
        fill_value=0
    )

    probabilities = model.predict_proba(X)[0]
    prediction = model.predict(X)[0]

    classes = model.classes_

    print("Predicted state:", prediction)
    print("\nClass probabilities:")

    for label, probability in zip(classes, probabilities):
        print(f"{label:12s}: {probability:.2%}")


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("\n" + "#" * 60)
    print("MULTI-MODEL SPEECH ANALYSIS")
    print("#" * 60)

    record_audio()

    predict_ravdess()
    predict_cremad()
    predict_mas()

    print("\n" + "#" * 60)
    print("ANALYSIS COMPLETED")
    print("#" * 60)

    print("\nAll three models analyzed the same recording.")
    print("Audio file:", AUDIO_PATH)


if __name__ == "__main__":
    main()
