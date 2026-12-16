
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]

EMOTIONS = [
    "angry",
    "disgust",
    "fearful",
    "happy",
    "neutral",
    "sad",
]

EMOTION_MAPPING = {
    emotion: index
    for index, emotion in enumerate(EMOTIONS)
}

COMBINED_DIR = (
    ROOT
    / "data"
    / "processed"
    / "COMBINED"
    / "wav2vec2"
    / "embedding_variants"
    / "WavLM_base_plus"
)

TESS_DIR = (
    ROOT
    / "data"
    / "processed"
    / "TESS"
    / "WavLM_base_plus"
)

OUTPUT_DIR = (
    ROOT
    / "data"
    / "processed"
    / "TESS"
    / "WavLM_base_plus"
    / "evaluation"
)

DATASETS = ["RAVDESS", "CREMA-D"]


def load_combined_training_data():

    all_embeddings = []
    all_metadata = []

    print("Loading combined training data...")

    for dataset_name in DATASETS:

        dataset_dir = COMBINED_DIR / dataset_name

        embedding_path = (
            dataset_dir / "mean_std_1536.npy"
        )

        metadata_path = (
            dataset_dir / "metadata.csv"
        )

        if not embedding_path.exists():
            raise FileNotFoundError(
                f"Missing embeddings: {embedding_path}"
            )

        if not metadata_path.exists():
            raise FileNotFoundError(
                f"Missing metadata: {metadata_path}"
            )

        embeddings = np.load(embedding_path)

        metadata = pd.read_csv(metadata_path)

        if len(embeddings) != len(metadata):
            raise ValueError(
                f"{dataset_name}: embeddings and metadata "
                "have different numbers of rows."
            )

        metadata["emotion"] = (
            metadata["emotion"]
            .astype(str)
            .str.lower()
        )

        mask = (
            metadata["emotion"]
            .isin(EMOTIONS)
            .to_numpy()
        )

        embeddings = embeddings[mask]

        metadata = (
            metadata.loc[mask]
            .copy()
            .reset_index(drop=True)
        )

        all_embeddings.append(embeddings)
        all_metadata.append(metadata)

        print(
            f"{dataset_name}: {embeddings.shape}"
        )

    X_train = np.vstack(
        all_embeddings
    ).astype(np.float32)

    train_metadata = pd.concat(
        all_metadata,
        ignore_index=True,
    )

    y_train = (
        train_metadata["emotion"]
        .map(EMOTION_MAPPING)
        .to_numpy(dtype=np.int64)
    )

    return X_train, y_train, train_metadata


def load_tess_data():

    print("\nLoading TESS evaluation data...")

    embedding_path = (
        TESS_DIR / "embeddings.npy"
    )

    metadata_path = (
        TESS_DIR / "metadata.csv"
    )

    if not embedding_path.exists():
        raise FileNotFoundError(
            f"Missing TESS embeddings: {embedding_path}"
        )

    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Missing TESS metadata: {metadata_path}"
        )

    X_test = np.load(
        embedding_path
    ).astype(np.float32)

    metadata = pd.read_csv(
        metadata_path
    )

    if len(X_test) != len(metadata):
        raise ValueError(
            "TESS embeddings and metadata "
            "have different numbers of rows."
        )

    metadata["emotion"] = (
        metadata["emotion"]
        .astype(str)
        .str.lower()
    )

    metadata = metadata.reset_index(drop=True)

    if not metadata["emotion"].isin(EMOTIONS).all():
        invalid = sorted(
            set(metadata["emotion"]) - set(EMOTIONS)
        )

        raise ValueError(
            f"Unexpected TESS emotion labels: {invalid}"
        )

    y_test = (
        metadata["emotion"]
        .map(EMOTION_MAPPING)
        .to_numpy(dtype=np.int64)
    )

    return X_test, y_test, metadata


def create_model():

    return Pipeline([
        ("scaler", StandardScaler()),
        (
            "mlp",
            MLPClassifier(
                hidden_layer_sizes=(256, 128),
                alpha=0.001,
                learning_rate_init=0.001,
                max_iter=250,
                early_stopping=True,
                random_state=42,
            ),
        ),
    ])


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Load training data
    X_train, y_train, train_metadata = (
        load_combined_training_data()
    )

    # Load independent TESS test data
    X_test, y_test, tess_metadata = (
        load_tess_data()
    )

    print("\n" + "=" * 65)
    print("DATASET INFORMATION")
    print("=" * 65)

    print(f"Training samples: {len(X_train)}")
    print(f"Training features: {X_train.shape[1]}")
    print(
        f"Training actors: "
        f"{train_metadata['actor_id'].nunique()}"
    )

    print(f"TESS test samples: {len(X_test)}")
    print(f"TESS features: {X_test.shape[1]}")

    if X_train.shape[1] != X_test.shape[1]:
        raise ValueError(
            "Training and TESS feature dimensions do not match."
        )

    # Train final model on all combined training data
    print("\nTraining final WavLM + MLP model...")

    model = create_model()

    model.fit(
        X_train,
        y_train,
    )

    print("Training completed.")

    # Save trained model
    model_path = (
        OUTPUT_DIR / "wavlm_mlp_final_model.joblib"
    )

    joblib.dump(
        model,
        model_path,
    )

    # Evaluate on independent TESS dataset
    print("\nEvaluating on TESS...")

    predictions = model.predict(
        X_test
    )

    accuracy = accuracy_score(
        y_test,
        predictions,
    )

    macro_precision = precision_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0,
    )

    macro_recall = recall_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0,
    )

    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0,
    )

    print("\n" + "=" * 65)
    print("FINAL WAVLM EVALUATION ON TESS")
    print("=" * 65)

    print(f"Accuracy:        {accuracy:.4f}")
    print(f"Macro Precision: {macro_precision:.4f}")
    print(f"Macro Recall:    {macro_recall:.4f}")
    print(f"Macro F1:        {macro_f1:.4f}")

    # Classification report
    report = classification_report(
        y_test,
        predictions,
        labels=list(range(len(EMOTIONS))),
        target_names=EMOTIONS,
        zero_division=0,
    )

    print("\nCLASSIFICATION REPORT")
    print(report)

    with open(
        OUTPUT_DIR / "classification_report.txt",
        "w",
        encoding="utf-8",
    ) as file:
        file.write(report)

    # Confusion matrix
    cm = confusion_matrix(
        y_test,
        predictions,
        labels=list(range(len(EMOTIONS))),
    )

    cm_df = pd.DataFrame(
        cm,
        index=EMOTIONS,
        columns=EMOTIONS,
    )

    cm_df.to_csv(
        OUTPUT_DIR / "confusion_matrix.csv"
    )

    fig, ax = plt.subplots(
        figsize=(9, 7)
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=EMOTIONS,
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        values_format="d",
        xticks_rotation=45,
    )

    plt.title(
        "WavLM + MLP - Independent TESS Evaluation"
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "confusion_matrix.png",
        dpi=300,
    )

    plt.close()

    # Save predictions
    predictions_df = tess_metadata.copy()

    predictions_df["true_emotion"] = [
        EMOTIONS[index]
        for index in y_test
    ]

    predictions_df["predicted_emotion"] = [
        EMOTIONS[index]
        for index in predictions
    ]

    predictions_df.to_csv(
        OUTPUT_DIR / "predictions.csv",
        index=False,
    )

    # Save overall metrics
    metrics_df = pd.DataFrame([{
        "model": "WavLM Base Plus + Mean Std + MLP",
        "training_samples": len(X_train),
        "test_samples": len(X_test),
        "features": X_train.shape[1],
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
    }])

    metrics_df.to_csv(
        OUTPUT_DIR / "metrics.csv",
        index=False,
    )

    print("\n" + "=" * 65)
    print("EVALUATION COMPLETED")
    print("=" * 65)

    print(f"Model saved: {model_path}")
    print(f"Results saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
