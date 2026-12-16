
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "COMBINED"
    / "wav2vec2"
    / "Logistic_Regression_combined.joblib"
)

TESS_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "TESS"
    / "wav2vec2"
)

EMBEDDINGS_FILE = TESS_DIR / "embeddings.npy"
METADATA_FILE = TESS_DIR / "metadata.csv"

OUTPUT_DIR = TESS_DIR / "combined_model_evaluation"

LABELS = [
    "angry",
    "disgust",
    "fearful",
    "happy",
    "neutral",
    "sad"
]


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("COMBINED MODEL - TESS EXTERNAL EVALUATION")
    print("=" * 60)

    required_files = [
        MODEL_FILE,
        EMBEDDINGS_FILE,
        METADATA_FILE
    ]

    for file_path in required_files:
        if not file_path.exists():
            raise FileNotFoundError(
                f"Required file not found: {file_path}"
            )

    print("\nLoading combined Logistic Regression model...")
    model = joblib.load(MODEL_FILE)

    print("Loading TESS embeddings...")
    X = np.load(EMBEDDINGS_FILE)

    print("Loading TESS metadata...")
    metadata = pd.read_csv(METADATA_FILE)

    y_true = metadata["emotion"].astype(str).to_numpy()

    if len(X) != len(y_true):
        raise ValueError(
            "Number of embeddings does not match metadata rows."
        )

    if X.ndim != 2 or X.shape[1] != 1536:
        raise ValueError(
            f"Expected embeddings shape (n, 1536), got {X.shape}"
        )

    if not set(y_true).issubset(set(LABELS)):
        raise ValueError(
            f"Unexpected emotion labels: {set(y_true) - set(LABELS)}"
        )

    model_features = getattr(model, "n_features_in_", None)

    if model_features is not None and model_features != X.shape[1]:
        raise ValueError(
            f"Model expects {model_features} features, "
            f"but TESS has {X.shape[1]}."
        )

    print("\nDataset information:")
    print(f"Test samples: {len(X)}")
    print(f"Embedding shape: {X.shape}")
    print(f"Unique speakers: {metadata['speaker_id'].nunique()}")

    print("\nEmotion distribution:")
    print(metadata["emotion"].value_counts().sort_index())

    print("\nRunning predictions...")
    y_pred = model.predict(X)

    accuracy = accuracy_score(y_true, y_pred)

    macro_precision = precision_score(
        y_true,
        y_pred,
        labels=LABELS,
        average="macro",
        zero_division=0
    )

    macro_recall = recall_score(
        y_true,
        y_pred,
        labels=LABELS,
        average="macro",
        zero_division=0
    )

    macro_f1 = f1_score(
        y_true,
        y_pred,
        labels=LABELS,
        average="macro",
        zero_division=0
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=LABELS,
        target_names=LABELS,
        zero_division=0
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=LABELS
    )

    print("\n" + "=" * 60)
    print("FINAL TESS RESULTS")
    print("=" * 60)

    print(f"Accuracy:        {accuracy:.4f}")
    print(f"Macro Precision: {macro_precision:.4f}")
    print(f"Macro Recall:    {macro_recall:.4f}")
    print(f"Macro F1:        {macro_f1:.4f}")

    print("\nClassification report:")
    print(report)

    print("\nConfusion matrix:")
    print(cm)

    metrics = pd.DataFrame([{
        "model": "Logistic Regression",
        "dataset": "TESS",
        "test_samples": len(X),
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1
    }])

    metrics.to_csv(
        OUTPUT_DIR / "tess_metrics.csv",
        index=False
    )

    with open(
        OUTPUT_DIR / "tess_classification_report.txt",
        "w",
        encoding="utf-8"
    ) as file:
        file.write("Combined Logistic Regression - TESS Evaluation\n\n")
        file.write(f"Test samples: {len(X)}\n")
        file.write(f"Accuracy: {accuracy:.4f}\n")
        file.write(f"Macro Precision: {macro_precision:.4f}\n")
        file.write(f"Macro Recall: {macro_recall:.4f}\n")
        file.write(f"Macro F1: {macro_f1:.4f}\n\n")
        file.write(report)

    cm_df = pd.DataFrame(
        cm,
        index=LABELS,
        columns=LABELS
    )

    cm_df.to_csv(
        OUTPUT_DIR / "tess_confusion_matrix.csv"
    )

    predictions = metadata.copy()
    predictions["true_emotion"] = y_true
    predictions["predicted_emotion"] = y_pred
    predictions["correct"] = (
        predictions["true_emotion"]
        == predictions["predicted_emotion"]
    )

    predictions.to_csv(
        OUTPUT_DIR / "tess_predictions.csv",
        index=False
    )

    fig, ax = plt.subplots(figsize=(9, 7))

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=LABELS
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        xticks_rotation=45,
        values_format="d"
    )

    ax.set_title(
        "Combined Logistic Regression - TESS Confusion Matrix"
    )
    ax.set_xlabel("Predicted emotion")
    ax.set_ylabel("True emotion")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "tess_confusion_matrix.png",
        dpi=300
    )

    plt.close()

    print("\nAll results saved to:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
