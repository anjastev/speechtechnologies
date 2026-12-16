
from pathlib import Path
import sys
import joblib
import pandas as pd

from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from common_features import extract_common_features


TESS_DIR = ROOT / "data/raw/TESS"
MODELS_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "data/processed/TESS"

SHARED_LABELS = [
    "angry", "disgust", "fearful",
    "happy", "neutral", "sad"
]

LABEL_MAP = {
    "angry": "angry",
    "disgust": "disgust",
    "fear": "fearful",
    "happy": "happy",
    "neutral": "neutral",
    "sad": "sad",
}


def evaluate_model(model_name, model_path, data):
    bundle = joblib.load(model_path)

    model = bundle["model"]
    feature_columns = bundle["feature_columns"]

    X = data[feature_columns]
    y_true = data["emotion"]
    predictions = model.predict(X)

    # Predictions outside the six shared classes are counted as "other".
    predictions = [
        prediction if prediction in SHARED_LABELS else "other"
        for prediction in predictions
    ]

    accuracy = accuracy_score(y_true, predictions)
    macro_f1 = f1_score(
        y_true,
        predictions,
        labels=SHARED_LABELS,
        average="macro",
        zero_division=0
    )

    matrix = confusion_matrix(
        y_true,
        predictions,
        labels=SHARED_LABELS + ["other"]
    )

    print(f"\n===== {model_name} on TESS =====")
    print("Recordings:", len(data))
    print("Accuracy:", round(accuracy, 4))
    print("Macro F1:", round(macro_f1, 4))
    print("\nClassification report:")
    print(classification_report(
        y_true,
        predictions,
        labels=SHARED_LABELS,
        zero_division=0
    ))

    print("Confusion matrix (last column = other):")
    print(pd.DataFrame(
        matrix,
        index=SHARED_LABELS + ["other"],
        columns=SHARED_LABELS + ["other"]
    ))


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    rows = []

    audio_files = sorted(TESS_DIR.glob("*.wav"))

    print("TESS recordings found:", len(audio_files))

    for audio_path in audio_files:
        parts = audio_path.stem.split("_")
        emotion_code = parts[-1].lower()

        if emotion_code not in LABEL_MAP:
            continue

        features = extract_common_features(audio_path)
        features["filename"] = audio_path.name
        features["emotion"] = LABEL_MAP[emotion_code]
        rows.append(features)

    data = pd.DataFrame(rows)

    print("TESS recordings used:", len(data))
    print("Emotion distribution:")
    print(data["emotion"].value_counts().sort_index())

    data.to_csv(
        OUTPUT_DIR / "tess_common_features.csv",
        index=False
    )

    evaluate_model(
        "RAVDESS",
        MODELS_DIR / "ravdess_common_svm.joblib",
        data
    )

    evaluate_model(
        "CREMA-D",
        MODELS_DIR / "cremad_common_svm.joblib",
        data
    )


if __name__ == "__main__":
    main()
