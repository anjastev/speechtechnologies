
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline


ROOT = Path(__file__).resolve().parents[2]

BASE = (
    ROOT
    / "data"
    / "processed"
    / "COMBINED"
    / "wav2vec2"
    / "embedding_variants"
    / "WavLM_base_plus"
)

DATASETS = {
    "CREMA-D": {
        "embeddings": BASE / "CREMA-D" / "mean_std_1536.npy",
        "metadata": BASE / "CREMA-D" / "metadata.csv",
    },
    "RAVDESS": {
        "embeddings": BASE / "RAVDESS" / "mean_std_1536.npy",
        "metadata": BASE / "RAVDESS" / "metadata.csv",
    },
}

MODEL_DIR = ROOT / "models" / "emotion"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "combined_wavlm_mlp.joblib"
METADATA_PATH = MODEL_DIR / "combined_wavlm_mlp_metadata.json"


def load_dataset(dataset_name, paths):
    print(f"\nLoading {dataset_name}...")

    X = np.load(paths["embeddings"])
    metadata = pd.read_csv(paths["metadata"])

    if len(X) != len(metadata):
        raise ValueError(
            f"{dataset_name}: embeddings rows ({len(X)}) "
            f"do not match metadata rows ({len(metadata)})."
        )

    required = {"emotion", "actor_id"}
    missing = required - set(metadata.columns)

    if missing:
        raise ValueError(
            f"{dataset_name}: missing metadata columns: {missing}"
        )

    print(f"Embeddings: {X.shape}")
    print(f"Metadata: {metadata.shape}")
    print(f"Emotion classes: {sorted(metadata['emotion'].astype(str).unique())}")

    return X.astype(np.float32), metadata["emotion"].astype(str).to_numpy()


def main():
    X_parts = []
    y_parts = []

    for dataset_name, paths in DATASETS.items():
        X, y = load_dataset(dataset_name, paths)
        X_parts.append(X)
        y_parts.append(y)

    X = np.concatenate(X_parts, axis=0)
    y = np.concatenate(y_parts, axis=0)

    if X.ndim != 2 or X.shape[1] != 1536:
        raise ValueError(f"Expected 1536 features, received {X.shape}")

    if len(X) != len(y):
        raise ValueError("Feature and label counts do not match.")

    if not np.isfinite(X).all():
        raise ValueError("Embeddings contain NaN or infinite values.")

    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)

    print("\nCombined dataset")
    print(f"Samples: {len(X)}")
    print(f"Features: {X.shape[1]}")
    print(f"Classes: {list(encoder.classes_)}")

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", MLPClassifier(
            hidden_layer_sizes=(256, 128),
            activation="relu",
            alpha=0.001,
            learning_rate_init=0.001,
            max_iter=300,
            early_stopping=True,
            random_state=42,
        )),
    ])

    print("\nTraining final Emotion Recognition model...")
    model.fit(X, y_encoded)

    predictions = model.predict(X)
    training_accuracy = float(np.mean(predictions == y_encoded))

    joblib.dump(model, MODEL_PATH)

    metadata = {
        "model_name": "WavLM Base Plus Mean+Std MLP",
        "datasets": ["CREMA-D", "RAVDESS"],
        "embedding_dimension": 1536,
        "pooling": "mean_std",
        "classes": encoder.classes_.tolist(),
        "label_encoding": "LabelEncoder alphabetical order",
        "classifier": "MLPClassifier",
        "hidden_layer_sizes": [256, 128],
        "activation": "relu",
        "alpha": 0.001,
        "learning_rate_init": 0.001,
        "max_iter": 300,
        "early_stopping": True,
        "random_state": 42,
        "samples": int(len(X)),
        "training_accuracy": training_accuracy,
        "note": (
            "Training accuracy is not an independent evaluation metric. "
            "Previously established actor-independent evaluation results "
            "must be reported separately."
        ),
    }

    with open(METADATA_PATH, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4, ensure_ascii=False)

    print("\nModel saved successfully.")
    print(f"Model: {MODEL_PATH}")
    print(f"Metadata: {METADATA_PATH}")
    print(f"Training accuracy (not test accuracy): {training_accuracy:.4f}")


if __name__ == "__main__":
    main()
