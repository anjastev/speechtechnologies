import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from sklearn.metrics import (
    f1_score,
    accuracy_score,
)

from experiment_utils import (
    ROOT,
    make_output_dir,
)


VARIANT_ROOT = (
    ROOT
    / "data"
    / "processed"
    / "COMBINED"
    / "wav2vec2"
    / "embedding_variants"
)


def load_variant(variant_name):
    embeddings = []
    metadata_parts = []

    for dataset_name in [
        "RAVDESS",
        "CREMA-D",
    ]:

        folder = (
            VARIANT_ROOT / dataset_name
        )

        X = np.load(
            folder / f"{variant_name}.npy"
        )

        metadata = pd.read_csv(
            folder / "metadata.csv"
        )

        if len(X) != len(metadata):
            raise ValueError(
                f"{dataset_name}: embeddings и metadata "
                "не се совпаѓаат."
            )

        metadata = metadata.copy()

        metadata["dataset"] = dataset_name

        metadata["actor_id"] = (
            dataset_name
            + "_"
            + metadata["actor_id"].astype(str)
        )

        embeddings.append(X)
        metadata_parts.append(metadata)

    X_combined = np.vstack(
        embeddings
    ).astype(np.float32)

    metadata_combined = pd.concat(
        metadata_parts,
        ignore_index=True,
    )

    return X_combined, metadata_combined


def main():
    variants = [
        "mean_768",
        "mean_std_1536",
        "temporal_4608",
    ]

    models = {
        "Logistic_Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=1.0,
                max_iter=3000,
                class_weight="balanced",
                random_state=42,
            ),
        ),

        "SVM_RBF": make_pipeline(
            StandardScaler(),
            SVC(
                C=1.0,
                gamma="scale",
                class_weight="balanced",
            ),
        ),
    }

    results = []

    for variant in variants:

        print(f"\nPooling метод: {variant}")

        X, metadata = load_variant(variant)

        y = (
            metadata["emotion"]
            .astype(str)
            .str.lower()
            .to_numpy()
        )

        groups = metadata["actor_id"].to_numpy()

        cv = StratifiedGroupKFold(
            n_splits=5,
            shuffle=True,
            random_state=42,
        )

        for model_name, model in models.items():

            fold_scores = []
            fold_accuracies = []

            for fold, (train_idx, val_idx) in enumerate(
                cv.split(X, y, groups),
                start=1,
            ):

                model.fit(
                    X[train_idx],
                    y[train_idx],
                )

                predictions = model.predict(
                    X[val_idx]
                )

                score = f1_score(
                    y[val_idx],
                    predictions,
                    average="macro",
                    zero_division=0,
                )

                accuracy = accuracy_score(
                    y[val_idx],
                    predictions,
                )

                fold_scores.append(score)
                fold_accuracies.append(accuracy)

                print(
                    f"{model_name} | Fold {fold}: "
                    f"Macro F1 = {score:.4f}"
                )

            results.append({
                "embedding": variant,
                "model": model_name,
                "feature_count": X.shape[1],
                "macro_f1_mean": np.mean(fold_scores),
                "macro_f1_std": np.std(fold_scores),
                "accuracy_mean": np.mean(fold_accuracies),
            })

    output_dir = make_output_dir(
        "embedding_comparison"
    )

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "macro_f1_mean",
        ascending=False,
    )

    results_df.to_csv(
        output_dir / "embedding_variant_cv_results.csv",
        index=False,
    )

    print("\nКОНЕЧНИ РЕЗУЛТАТИ:")
    print(results_df.to_string(index=False))

    print("\nЗачувано во:")
    print(output_dir)


if __name__ == "__main__":
    main()