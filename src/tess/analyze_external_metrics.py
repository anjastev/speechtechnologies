
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support
)


# Project root directory
ROOT_DIR = Path(__file__).resolve().parents[2]

# Input and output paths
DATA_PATH = ROOT_DIR / "data" / "processed" / "TESS" / "tess_common_features.csv"
OUTPUT_DIR = ROOT_DIR / "data" / "processed" / "TESS"
OUTPUT_PATH = OUTPUT_DIR / "external_metrics.csv"

# Six shared emotion classes
LABELS = [
    "angry",
    "disgust",
    "fearful",
    "happy",
    "neutral",
    "sad"
]

# Models to evaluate
MODELS = {
    "RAVDESS": ROOT_DIR / "models" / "ravdess_common_svm.joblib",
    "CREMA-D": ROOT_DIR / "models" / "cremad_common_svm.joblib"
}


def evaluate_model(name, model_path, data):
    """Calculate external evaluation metrics for one model."""

    bundle = joblib.load(model_path)

    X = data[bundle["feature_columns"]]
    y_true = data["emotion"]

    predictions = bundle["model"].predict(X)

    # Predictions outside the six shared classes are treated as "other"
    predictions = [
        prediction if prediction in LABELS else "other"
        for prediction in predictions
    ]

    accuracy = accuracy_score(y_true, predictions)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        predictions,
        labels=LABELS,
        average="macro",
        zero_division=0
    )

    return {
        "model": name,
        "accuracy": accuracy,
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1": f1
    }


def main():
    print("Loading TESS features...")

    data = pd.read_csv(DATA_PATH)

    print(f"Loaded {len(data)} recordings.")

    results = []

    for name, model_path in MODELS.items():
        print(f"\nEvaluating {name}...")

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found: {model_path}"
            )

        result = evaluate_model(name, model_path, data)
        results.append(result)

        print(f"Accuracy:         {result['accuracy']:.4f}")
        print(f"Macro Precision:  {result['macro_precision']:.4f}")
        print(f"Macro Recall:     {result['macro_recall']:.4f}")
        print(f"Macro F1-score:   {result['macro_f1']:.4f}")

    results_df = pd.DataFrame(results)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(OUTPUT_PATH, index=False)

    print("\nFinal comparison:")
    print(results_df.to_string(index=False))

    print(f"\nResults saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
