
from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)
from joblib import dump


ROOT = Path("data/processed/COMBINED/wav2vec2/embedding_variants/WavLM_base_plus")
TESS_ROOT = Path("data/processed/TESS/WavLM_base_plus")
OUTPUT = TESS_ROOT / "dataset_balance_experiment"

EMOTIONS = ["angry", "disgust", "fearful", "happy", "neutral", "sad"]
LABEL_TO_ID = {label: i for i, label in enumerate(EMOTIONS)}

RANDOM_STATE = 42


def load_dataset(name):
    folder = ROOT / name

    embeddings = np.load(folder / "mean_std_1536.npy")
    metadata = pd.read_csv(folder / "metadata.csv")

    metadata["emotion"] = metadata["emotion"].str.lower()

    if len(embeddings) != len(metadata):
        raise ValueError(f"{name}: embeddings and metadata have different lengths.")

    if not set(metadata["emotion"]).issubset(EMOTIONS):
        raise ValueError(f"{name}: unexpected emotion labels found.")

    return embeddings, metadata


def evaluate_model(name, X_train, y_train, X_test, y_test):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = MLPClassifier(
        hidden_layer_sizes=(256, 128),
        alpha=0.001,
        learning_rate_init=0.001,
        max_iter=250,
        early_stopping=True,
        random_state=RANDOM_STATE
    )

    model.fit(X_train_scaled, y_train)
    predictions = model.predict(X_test_scaled)

    metrics = {
        "model": name,
        "accuracy": float(accuracy_score(y_test, predictions)),
        "macro_precision": float(
            precision_score(y_test, predictions, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(y_test, predictions, average="macro", zero_division=0)
        ),
        "macro_f1": float(
            f1_score(y_test, predictions, average="macro", zero_division=0)
        )
    }

    print(f"\n{'=' * 55}")
    print(name)
    print("=" * 55)
    print(json.dumps(metrics, indent=4))
    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=list(range(len(EMOTIONS))),
            target_names=EMOTIONS,
            zero_division=0
        )
    )

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=list(range(len(EMOTIONS)))
    )

    model_folder = OUTPUT / name
    model_folder.mkdir(parents=True, exist_ok=True)

    dump(model, model_folder / "model.joblib")
    dump(scaler, model_folder / "scaler.joblib")

    pd.DataFrame(
        matrix,
        index=EMOTIONS,
        columns=EMOTIONS
    ).to_csv(model_folder / "confusion_matrix.csv")

    pd.DataFrame({
        "true_emotion": [EMOTIONS[i] for i in y_test],
        "predicted_emotion": [EMOTIONS[i] for i in predictions]
    }).to_csv(model_folder / "predictions.csv", index=False)

    with open(model_folder / "metrics.json", "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    return metrics


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    print("Loading WavLM training embeddings...")

    X_ravdess, meta_ravdess = load_dataset("RAVDESS")
    X_cremad, meta_cremad = load_dataset("CREMA-D")

    print("RAVDESS:", X_ravdess.shape)
    print("CREMA-D:", X_cremad.shape)

    X_tess = np.load(TESS_ROOT / "embeddings.npy")
    meta_tess = pd.read_csv(TESS_ROOT / "metadata.csv")
    meta_tess["emotion"] = meta_tess["emotion"].str.lower()

    if len(X_tess) != len(meta_tess):
        raise ValueError("TESS embeddings and metadata have different lengths.")

    if not set(meta_tess["emotion"]).issubset(EMOTIONS):
        raise ValueError("Unexpected emotion labels found in TESS.")

    print("TESS:", X_tess.shape)

    # Prepare original combined training dataset.
    X_original = np.vstack([X_ravdess, X_cremad])

    y_original = np.concatenate([
        meta_ravdess["emotion"].map(LABEL_TO_ID).to_numpy(),
        meta_cremad["emotion"].map(LABEL_TO_ID).to_numpy()
    ])

    y_tess = meta_tess["emotion"].map(LABEL_TO_ID).to_numpy()

    print("\nOriginal training distribution:")
    print(pd.Series(
        np.concatenate([
            meta_ravdess["emotion"].to_numpy(),
            meta_cremad["emotion"].to_numpy()
        ])
    ).value_counts().sort_index())

    # Experiment: downsample CREMA-D to match RAVDESS
    # separately for every emotion.
    rng = np.random.default_rng(RANDOM_STATE)
    selected_cremad_indices = []

    for emotion in EMOTIONS:
        ravdess_count = int((meta_ravdess["emotion"] == emotion).sum())

        cremad_indices = np.flatnonzero(
            meta_cremad["emotion"].to_numpy() == emotion
        )

        if len(cremad_indices) < ravdess_count:
            raise ValueError(
                f"Not enough CREMA-D samples for emotion: {emotion}"
            )

        selected = rng.choice(
            cremad_indices,
            size=ravdess_count,
            replace=False
        )

        selected_cremad_indices.extend(selected.tolist())

    selected_cremad_indices = np.array(selected_cremad_indices)

    X_balanced = np.vstack([
        X_ravdess,
        X_cremad[selected_cremad_indices]
    ])

    balanced_emotions = pd.concat([
        meta_ravdess["emotion"],
        meta_cremad.iloc[selected_cremad_indices]["emotion"]
    ], ignore_index=True)

    y_balanced = balanced_emotions.map(LABEL_TO_ID).to_numpy()

    print("\nBalanced training distribution:")
    print(pd.crosstab(
        balanced_emotions,
        ["RAVDESS + selected CREMA-D"]
    ))

    print("\nBalanced total samples:", len(X_balanced))
    print("Original total samples:", len(X_original))

    # Evaluate both models on exactly the same untouched TESS set.
    baseline_metrics = evaluate_model(
        "baseline_original_data",
        X_original,
        y_original,
        X_tess,
        y_tess
    )

    balanced_metrics = evaluate_model(
        "balanced_datasets",
        X_balanced,
        y_balanced,
        X_tess,
        y_tess
    )

    comparison = pd.DataFrame([
        baseline_metrics,
        balanced_metrics
    ])

    comparison.to_csv(OUTPUT / "comparison.csv", index=False)

    print("\nFINAL COMPARISON")
    print(comparison.to_string(index=False))

    print("\nExperiment completed.")
    print("Results saved to:", OUTPUT)


if __name__ == "__main__":
    main()
