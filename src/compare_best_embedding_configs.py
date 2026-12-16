
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score


ROOT = Path(__file__).resolve().parent.parent

EMOTIONS = [
    "angry",
    "disgust",
    "fearful",
    "happy",
    "neutral",
    "sad",
]

BASE_DIR = (
    ROOT
    / "data"
    / "processed"
    / "COMBINED"
    / "wav2vec2"
    / "embedding_variants"
)

OUTPUT_DIR = (
    ROOT
    / "data"
    / "processed"
    / "COMBINED"
    / "wav2vec2"
    / "best_config_comparison"
)

DATASETS = ["RAVDESS", "CREMA-D"]

CONFIGS = {
    "Wav2Vec2 Mean": {
        "folder": "",
        "file": "mean_768.npy",
    },
    "WavLM Mean": {
        "folder": "WavLM_base_plus",
        "file": "mean_768.npy",
    },
    "WavLM Mean + Std": {
        "folder": "WavLM_base_plus",
        "file": "mean_std_1536.npy",
    },
}


def load_configuration(config_name, config):

    all_embeddings = []
    all_metadata = []

    for dataset_name in DATASETS:

        dataset_dir = BASE_DIR

        if config["folder"]:
            dataset_dir = dataset_dir / config["folder"]

        dataset_dir = dataset_dir / dataset_name

        embedding_path = (
            dataset_dir / config["file"]
        )

        metadata_path = (
            dataset_dir / "metadata.csv"
        )

        if not embedding_path.exists():
            raise FileNotFoundError(
                f"Недостасува embedding: {embedding_path}"
            )

        if not metadata_path.exists():
            raise FileNotFoundError(
                f"Недостасува metadata: {metadata_path}"
            )

        embeddings = np.load(embedding_path)

        original_metadata = pd.read_csv(
            metadata_path
        )

        if len(embeddings) != len(original_metadata):
            raise ValueError(
                f"{config_name} - {dataset_name}: "
                "бројот на embeddings не се совпаѓа "
                "со бројот на metadata записи."
            )

        original_metadata["emotion"] = (
            original_metadata["emotion"]
            .astype(str)
            .str.lower()
        )

        mask = (
            original_metadata["emotion"]
            .isin(EMOTIONS)
            .to_numpy()
        )

        embeddings = embeddings[mask]

        metadata = (
            original_metadata.loc[mask]
            .copy()
            .reset_index(drop=True)
        )

        # Actor IDs се раздвојуваат меѓу датасетите
        metadata["actor_id"] = (
            dataset_name
            + "_"
            + metadata["actor_id"].astype(str)
        )

        all_embeddings.append(embeddings)
        all_metadata.append(metadata)

        print(
            f"{config_name} | {dataset_name}: "
            f"{embeddings.shape}"
        )

    X = np.vstack(all_embeddings).astype(
        np.float32
    )

    metadata = pd.concat(
        all_metadata,
        ignore_index=True,
    )

    # Convert emotion labels to numeric values
    emotion_mapping = {
        emotion: index
        for index, emotion in enumerate(EMOTIONS)
    }

    y = metadata["emotion"].map(
        emotion_mapping
    ).to_numpy(dtype=np.int64)

    groups = metadata["actor_id"].to_numpy()

    return X, y, groups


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

    cv = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    fold_results = []
    summary_results = []

    for config_name, config in CONFIGS.items():

        print("\n" + "=" * 70)
        print(f"CONFIGURATION: {config_name}")
        print("=" * 70)

        X, y, groups = load_configuration(
            config_name,
            config,
        )

        print(f"Samples: {len(X)}")
        print(f"Features: {X.shape[1]}")
        print(f"Actors: {len(np.unique(groups))}")

        fold_accuracies = []
        fold_f1_scores = []

        for fold, (train_idx, test_idx) in enumerate(
            cv.split(X, y, groups),
            start=1,
        ):

            X_train = X[train_idx]
            X_test = X[test_idx]

            y_train = y[train_idx]
            y_test = y[test_idx]

            train_actors = set(
                groups[train_idx]
            )

            test_actors = set(
                groups[test_idx]
            )

            if train_actors.intersection(test_actors):
                raise ValueError(
                    "Actor leakage detected!"
                )

            model = create_model()

            model.fit(
                X_train,
                y_train,
            )

            predictions = model.predict(
                X_test
            )

            accuracy = accuracy_score(
                y_test,
                predictions,
            )

            macro_f1 = f1_score(
                y_test,
                predictions,
                average="macro",
            )

            fold_accuracies.append(accuracy)
            fold_f1_scores.append(macro_f1)

            fold_results.append({
                "configuration": config_name,
                "fold": fold,
                "accuracy": accuracy,
                "macro_f1": macro_f1,
                "train_samples": len(train_idx),
                "test_samples": len(test_idx),
                "train_actors": len(train_actors),
                "test_actors": len(test_actors),
            })

            print(
                f"Fold {fold}: "
                f"Accuracy={accuracy:.4f}, "
                f"Macro F1={macro_f1:.4f}"
            )

        mean_f1 = np.mean(fold_f1_scores)
        std_f1 = np.std(fold_f1_scores)

        mean_accuracy = np.mean(fold_accuracies)
        std_accuracy = np.std(fold_accuracies)

        summary_results.append({
            "configuration": config_name,
            "features": X.shape[1],
            "macro_f1_mean": mean_f1,
            "macro_f1_std": std_f1,
            "accuracy_mean": mean_accuracy,
            "accuracy_std": std_accuracy,
        })

        print(f"\n{config_name} SUMMARY")
        print(f"Mean Macro F1: {mean_f1:.4f}")
        print(f"Std Macro F1: {std_f1:.4f}")
        print(f"Mean Accuracy: {mean_accuracy:.4f}")

    folds_df = pd.DataFrame(fold_results)

    summary_df = pd.DataFrame(
        summary_results
    )

    summary_df = summary_df.sort_values(
        "macro_f1_mean",
        ascending=False,
    )

    folds_df.to_csv(
        OUTPUT_DIR / "fold_results.csv",
        index=False,
    )

    summary_df.to_csv(
        OUTPUT_DIR / "summary_results.csv",
        index=False,
    )

    print("\n" + "=" * 75)
    print("FINAL BEST EMBEDDING CONFIGURATION COMPARISON")
    print("=" * 75)

    print(
        summary_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print(f"\nResults saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
