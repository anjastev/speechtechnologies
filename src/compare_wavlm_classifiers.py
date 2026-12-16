
from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier

from xgboost import XGBClassifier


ROOT = Path(__file__).resolve().parents[1]

EMBEDDING_ROOT = (
    ROOT
    / "data"
    / "processed"
    / "COMBINED"
    / "wav2vec2"
    / "embedding_variants"
    / "WavLM_base_plus"
)

OUTPUT_DIR = (
    ROOT
    / "data"
    / "processed"
    / "COMBINED"
    / "wav2vec2"
    / "WavLM_base_plus"
    / "classifier_comparison"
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


def load_dataset(dataset_name):
    dataset_dir = EMBEDDING_ROOT / dataset_name

    embeddings = np.load(dataset_dir / "mean_std_1536.npy")
    metadata = pd.read_csv(dataset_dir / "metadata.csv")

    if len(embeddings) != len(metadata):
        raise ValueError(
            f"{dataset_name}: бројот на embeddings и metadata записи не се совпаѓа."
        )

    required_columns = {"emotion", "actor_id"}

    if not required_columns.issubset(metadata.columns):
        raise ValueError(
            f"{dataset_name}: metadata мора да ги содржи колоните "
            f"{required_columns}. Пронајдени: {list(metadata.columns)}"
        )

    metadata["emotion"] = metadata["emotion"].astype(str).str.lower()

    mask = metadata["emotion"].isin(LABELS)

    embeddings = embeddings[mask.to_numpy()]
    metadata = metadata.loc[mask].copy()

    # Actor IDs мора да бидат различни меѓу двата датасета.
    metadata["group_id"] = (
        dataset_name + "_" + metadata["actor_id"].astype(str)
    )

    return embeddings, metadata


def load_combined_data():
    X_ravdess, meta_ravdess = load_dataset("RAVDESS")
    X_cremad, meta_cremad = load_dataset("CREMA-D")

    X = np.vstack([X_ravdess, X_cremad])

    metadata = pd.concat(
        [meta_ravdess, meta_cremad],
        ignore_index=True
    )

    y = metadata["emotion"].to_numpy()
    groups = metadata["group_id"].to_numpy()

    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)

    return X, y_encoded, groups, encoder.classes_


def build_models():
    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                C=1.0,
                max_iter=5000,
                class_weight="balanced",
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
        ]),

        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_features="sqrt",
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1
        ),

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

        "XGBoost": XGBClassifier(
            objective="multi:softprob",
            num_class=len(LABELS),
            n_estimators=500,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            eval_metric="mlogloss",
            random_state=42,
            n_jobs=-1
        )
    }


def main():
    print("Loading WavLM embeddings...")

    X, y, groups, classes = load_combined_data()

    print(f"Total samples: {len(X)}")
    print(f"Embedding dimensions: {X.shape[1]}")
    print(f"Number of actors: {len(np.unique(groups))}")
    print(f"Classes: {list(classes)}")

    cv = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    models = build_models()

    all_results = []
    fold_results = []

    for model_name, model in models.items():
        print(f"\n{'=' * 60}")
        print(f"Evaluating: {model_name}")
        print(f"{'=' * 60}")

        for fold, (train_idx, test_idx) in enumerate(
            cv.split(X, y, groups),
            start=1
        ):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            model.fit(X_train, y_train)
            predictions = model.predict(X_test)

            accuracy = accuracy_score(y_test, predictions)
            macro_f1 = f1_score(
                y_test,
                predictions,
                average="macro"
            )

            fold_results.append({
                "model": model_name,
                "fold": fold,
                "accuracy": accuracy,
                "macro_f1": macro_f1,
                "train_samples": len(train_idx),
                "test_samples": len(test_idx),
                "train_actors": len(np.unique(groups[train_idx])),
                "test_actors": len(np.unique(groups[test_idx]))
            })

            print(
                f"Fold {fold}: "
                f"Accuracy={accuracy:.4f}, "
                f"Macro F1={macro_f1:.4f}"
            )

        model_folds = [
            row for row in fold_results
            if row["model"] == model_name
        ]

        f1_scores = [row["macro_f1"] for row in model_folds]
        accuracies = [row["accuracy"] for row in model_folds]

        all_results.append({
            "model": model_name,
            "macro_f1_mean": np.mean(f1_scores),
            "macro_f1_std": np.std(f1_scores),
            "accuracy_mean": np.mean(accuracies),
            "accuracy_std": np.std(accuracies)
        })

        print(
            f"\n{model_name} summary:"
            f"\nMean Macro F1: {np.mean(f1_scores):.4f}"
            f"\nStd Macro F1:  {np.std(f1_scores):.4f}"
            f"\nMean Accuracy: {np.mean(accuracies):.4f}"
        )

    results_df = pd.DataFrame(all_results)
    results_df = results_df.sort_values(
        "macro_f1_mean",
        ascending=False
    )

    folds_df = pd.DataFrame(fold_results)

    results_df.to_csv(
        OUTPUT_DIR / "wavlm_classifier_comparison.csv",
        index=False
    )

    folds_df.to_csv(
        OUTPUT_DIR / "wavlm_classifier_fold_results.csv",
        index=False
    )

    print("\n" + "=" * 70)
    print("FINAL CLASSIFIER COMPARISON")
    print("=" * 70)

    print(results_df.to_string(index=False))

    print("\nResults saved to:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
