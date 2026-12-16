
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score

from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC


ROOT = Path(__file__).resolve().parents[1]

EMBEDDING_ROOT = (
    ROOT
    / "data"
    / "processed"
    / "COMBINED"
    / "wav2vec2"
    / "embedding_variants"
)

WAVLM_ROOT = EMBEDDING_ROOT / "WavLM_base_plus"

OUTPUT_DIR = (
    ROOT
    / "data"
    / "processed"
    / "COMBINED"
    / "wav2vec2"
    / "WavLM_base_plus"
    / "pooling_comparison"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LABELS = [
    "angry",
    "disgust",
    "fearful",
    "happy",
    "neutral",
    "sad",
]


def load_metadata(dataset_name):
    dataset_dir = WAVLM_ROOT / dataset_name

    metadata = pd.read_csv(dataset_dir / "metadata.csv")

    metadata["emotion"] = (
        metadata["emotion"].astype(str).str.lower()
    )

    metadata = metadata[
        metadata["emotion"].isin(LABELS)
    ].copy()

    metadata["group_id"] = (
        dataset_name + "_"
        + metadata["actor_id"].astype(str)
    )

    return metadata


def load_embeddings(dataset_name, pooling):
    dataset_dir = WAVLM_ROOT / dataset_name

    if pooling == "mean":
        embedding_path = dataset_dir / "mean_768.npy"

    elif pooling == "mean_std":
        embedding_path = dataset_dir / "mean_std_1536.npy"

    else:
        raise ValueError(f"Unknown pooling: {pooling}")

    if not embedding_path.exists():
        raise FileNotFoundError(
            f"Missing embeddings: {embedding_path}"
        )

    return np.load(embedding_path)


def load_combined_data(pooling):
    X_ravdess = load_embeddings("RAVDESS", pooling)
    X_cremad = load_embeddings("CREMA-D", pooling)

    meta_ravdess = load_metadata("RAVDESS")
    meta_cremad = load_metadata("CREMA-D")

    if len(X_ravdess) != len(meta_ravdess):
        raise ValueError("RAVDESS embeddings/metadata mismatch")

    if len(X_cremad) != len(meta_cremad):
        raise ValueError("CREMA-D embeddings/metadata mismatch")

    X = np.vstack([X_ravdess, X_cremad])

    metadata = pd.concat(
        [meta_ravdess, meta_cremad],
        ignore_index=True
    )

    y = metadata["emotion"].to_numpy()
    groups = metadata["group_id"].to_numpy()

    encoder = LabelEncoder()
    y = encoder.fit_transform(y)

    return X, y, groups


def build_models():
    return {
        "MLP": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", MLPClassifier(
                hidden_layer_sizes=(256, 128),
                activation="relu",
                alpha=0.001,
                learning_rate_init=0.001,
                max_iter=300,
                early_stopping=True,
                random_state=42
            ))
        ]),

        "SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", SVC(
                C=1.0,
                kernel="rbf",
                gamma="scale",
                class_weight="balanced"
            ))
        ])
    }


def main():
    pooling_methods = [
        "mean",
        "mean_std"
    ]

    models = build_models()

    all_results = []
    fold_results = []

    # Се користат исти fold поделби за двете pooling стратегии.
    reference_splits = None

    for pooling in pooling_methods:
        print("\n" + "=" * 65)
        print(f"POOLING STRATEGY: {pooling}")
        print("=" * 65)

        X, y, groups = load_combined_data(pooling)

        print(f"Samples: {len(X)}")
        print(f"Features: {X.shape[1]}")
        print(f"Actors: {len(np.unique(groups))}")

        cv = StratifiedGroupKFold(
            n_splits=5,
            shuffle=True,
            random_state=42
        )

        current_splits = list(cv.split(X, y, groups))

        if reference_splits is None:
            reference_splits = current_splits
        else:
            for (train_a, test_a), (train_b, test_b) in zip(
                reference_splits, current_splits
            ):
                if not (
                    np.array_equal(train_a, train_b)
                    and np.array_equal(test_a, test_b)
                ):
                    raise ValueError("CV splits do not match!")

        for model_name, model in models.items():
            print(f"\nEvaluating {model_name}...")

            accuracies = []
            f1_scores = []

            for fold, (train_idx, test_idx) in enumerate(
                current_splits,
                start=1
            ):
                X_train = X[train_idx]
                X_test = X[test_idx]

                y_train = y[train_idx]
                y_test = y[test_idx]

                model.fit(X_train, y_train)

                predictions = model.predict(X_test)

                accuracy = accuracy_score(
                    y_test, predictions
                )

                macro_f1 = f1_score(
                    y_test,
                    predictions,
                    average="macro"
                )

                accuracies.append(accuracy)
                f1_scores.append(macro_f1)

                fold_results.append({
                    "pooling": pooling,
                    "model": model_name,
                    "fold": fold,
                    "accuracy": accuracy,
                    "macro_f1": macro_f1
                })

                print(
                    f"Fold {fold}: "
                    f"Accuracy={accuracy:.4f}, "
                    f"Macro F1={macro_f1:.4f}"
                )

            mean_f1 = np.mean(f1_scores)
            std_f1 = np.std(f1_scores)
            mean_accuracy = np.mean(accuracies)

            all_results.append({
                "pooling": pooling,
                "model": model_name,
                "features": X.shape[1],
                "macro_f1_mean": mean_f1,
                "macro_f1_std": std_f1,
                "accuracy_mean": mean_accuracy,
                "accuracy_std": np.std(accuracies)
            })

            print(
                f"\n{model_name} - {pooling}"
                f"\nMean Macro F1: {mean_f1:.4f}"
                f"\nStd Macro F1: {std_f1:.4f}"
                f"\nMean Accuracy: {mean_accuracy:.4f}"
            )

    results_df = pd.DataFrame(all_results)

    results_df = results_df.sort_values(
        "macro_f1_mean",
        ascending=False
    )

    folds_df = pd.DataFrame(fold_results)

    results_df.to_csv(
        OUTPUT_DIR / "wavlm_pooling_comparison.csv",
        index=False
    )

    folds_df.to_csv(
        OUTPUT_DIR / "wavlm_pooling_fold_results.csv",
        index=False
    )

    print("\n" + "=" * 75)
    print("FINAL WAVLM POOLING COMPARISON")
    print("=" * 75)

    print(results_df.to_string(index=False))

    print("\nResults saved to:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
