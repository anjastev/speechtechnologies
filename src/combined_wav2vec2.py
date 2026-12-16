
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

DATASETS = {
    "RAVDESS": ROOT / "data/processed/RAVDESS/wav2vec2",
    "CREMA-D": ROOT / "data/processed/CREMA-D/wav2vec2",
}

OUTPUT_DIR = ROOT / "data/processed/COMBINED/wav2vec2"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SHARED_EMOTIONS = [
    "angry",
    "disgust",
    "fearful",
    "happy",
    "neutral",
    "sad",
]


# ============================================================
# LOAD DATASET
# ============================================================

def load_dataset(name, folder):

    print(f"\nLoading {name}...")

    embeddings = np.load(folder / "embeddings.npy")
    metadata = pd.read_csv(folder / "metadata.csv")

    if len(embeddings) != len(metadata):
        raise ValueError(
            f"{name}: embeddings and metadata have different lengths!"
        )

    metadata = metadata.copy()
    metadata["dataset"] = name

    # Keep only the six shared emotions
    mask = metadata["emotion"].isin(SHARED_EMOTIONS)

    embeddings = embeddings[mask.to_numpy()]
    metadata = metadata.loc[mask].reset_index(drop=True)

    print(f"{name} samples: {len(metadata)}")
    print(f"Embedding shape: {embeddings.shape}")
    print(f"Actors: {metadata['actor_id'].nunique()}")

    return embeddings, metadata


# ============================================================
# EVALUATION FUNCTION
# ============================================================

def calculate_metrics(y_true, y_pred):

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_precision": precision_score(
            y_true,
            y_pred,
            labels=SHARED_EMOTIONS,
            average="macro",
            zero_division=0
        ),
        "macro_recall": recall_score(
            y_true,
            y_pred,
            labels=SHARED_EMOTIONS,
            average="macro",
            zero_division=0
        ),
        "macro_f1": f1_score(
            y_true,
            y_pred,
            labels=SHARED_EMOTIONS,
            average="macro",
            zero_division=0
        )
    }


# ============================================================
# MAIN
# ============================================================

def main():

    all_embeddings = []
    all_metadata = []

    # --------------------------------------------------------
    # 1. LOAD AND COMBINE DATASETS
    # --------------------------------------------------------

    for name, folder in DATASETS.items():

        embeddings, metadata = load_dataset(name, folder)

        all_embeddings.append(embeddings)
        all_metadata.append(metadata)

    X = np.vstack(all_embeddings)

    metadata = pd.concat(
        all_metadata,
        ignore_index=True
    )

    y = metadata["emotion"].to_numpy()
    groups = metadata["actor_id"].to_numpy()

    print("\n" + "=" * 55)
    print("COMBINED DATASET")
    print("=" * 55)

    print("Total samples:", len(metadata))
    print("Embedding shape:", X.shape)
    print("Unique actors:", metadata["actor_id"].nunique())

    print("\nEmotion distribution:")
    print(metadata["emotion"].value_counts().sort_index())

    print("\nDataset distribution:")
    print(metadata["dataset"].value_counts())

    # Save combined data
    np.save(
        OUTPUT_DIR / "combined_embeddings.npy",
        X
    )

    metadata.to_csv(
        OUTPUT_DIR / "combined_metadata.csv",
        index=False
    )

    # --------------------------------------------------------
    # 2. ACTOR-INDEPENDENT TRAIN/TEST SPLIT
    # --------------------------------------------------------

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=42
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups)
    )

    X_train = X[train_idx]
    X_test = X[test_idx]

    y_train = y[train_idx]
    y_test = y[test_idx]

    train_actors = set(groups[train_idx])
    test_actors = set(groups[test_idx])

    print("\nTrain samples:", len(train_idx))
    print("Test samples:", len(test_idx))
    print("Train actors:", len(train_actors))
    print("Test actors:", len(test_actors))

    overlap = train_actors.intersection(test_actors)

    print("Actor overlap:", overlap)

    if overlap:
        raise ValueError(
            "Data leakage detected: actors appear in both sets!"
        )

    # Metadata belonging to the test set
    test_metadata = metadata.iloc[test_idx].reset_index(drop=True)

    # --------------------------------------------------------
    # 3. DEFINE MODELS
    # --------------------------------------------------------

    models = {

        "SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("model", SVC(
                kernel="rbf",
                C=1.0,
                gamma="scale",
                class_weight="balanced"
            ))
        ]),

        "Logistic_Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                C=1.0,
                max_iter=3000,
                class_weight="balanced"
            ))
        ])

    }

    overall_results = []
    dataset_results_all = []

    # --------------------------------------------------------
    # 4. TRAIN AND EVALUATE MODELS
    # --------------------------------------------------------

    for model_name, model in models.items():

        print("\n" + "=" * 55)
        print(model_name)
        print("=" * 55)

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        # ----------------------------------------------------
        # OVERALL EVALUATION
        # ----------------------------------------------------

        metrics = calculate_metrics(
            y_test,
            predictions
        )

        print("\nOVERALL RESULTS")
        print("-" * 35)

        print(f"Accuracy: {metrics['accuracy']:.4f}")
        print(f"Macro Precision: {metrics['macro_precision']:.4f}")
        print(f"Macro Recall: {metrics['macro_recall']:.4f}")
        print(f"Macro F1: {metrics['macro_f1']:.4f}")

        print("\nClassification report:")

        report = classification_report(
            y_test,
            predictions,
            labels=SHARED_EMOTIONS,
            zero_division=0
        )

        print(report)

        overall_results.append({
            "model": model_name,
            **metrics
        })

        # Save overall classification report
        report_dict = classification_report(
            y_test,
            predictions,
            labels=SHARED_EMOTIONS,
            output_dict=True,
            zero_division=0
        )

        pd.DataFrame(report_dict).transpose().to_csv(
            OUTPUT_DIR / f"{model_name}_report.csv"
        )

        # Save overall confusion matrix
        cm = confusion_matrix(
            y_test,
            predictions,
            labels=SHARED_EMOTIONS
        )

        pd.DataFrame(
            cm,
            index=SHARED_EMOTIONS,
            columns=SHARED_EMOTIONS
        ).to_csv(
            OUTPUT_DIR / f"{model_name}_confusion_matrix.csv"
        )

        # ----------------------------------------------------
        # DATASET-SPECIFIC EVALUATION
        # ----------------------------------------------------

        print("\nEVALUATION BY DATASET")

        dataset_predictions = test_metadata.copy()
        dataset_predictions["predicted_emotion"] = predictions

        for dataset_name in ["RAVDESS", "CREMA-D"]:

            dataset_mask = (
                test_metadata["dataset"].to_numpy()
                == dataset_name
            )

            if dataset_mask.sum() == 0:

                print(f"\n{dataset_name}: No test samples.")
                continue

            y_dataset = y_test[dataset_mask]

            pred_dataset = predictions[dataset_mask]

            dataset_metrics = calculate_metrics(
                y_dataset,
                pred_dataset
            )

            print("\n" + dataset_name)
            print("-" * 35)

            print(
                f"Test samples: {dataset_mask.sum()}"
            )

            print(
                f"Accuracy: {dataset_metrics['accuracy']:.4f}"
            )

            print(
                f"Macro Precision: {dataset_metrics['macro_precision']:.4f}"
            )

            print(
                f"Macro Recall: {dataset_metrics['macro_recall']:.4f}"
            )

            print(
                f"Macro F1: {dataset_metrics['macro_f1']:.4f}"
            )

            dataset_results_all.append({
                "model": model_name,
                "dataset": dataset_name,
                "test_samples": int(dataset_mask.sum()),
                **dataset_metrics
            })

            # Dataset-specific classification report
            dataset_report = classification_report(
                y_dataset,
                pred_dataset,
                labels=SHARED_EMOTIONS,
                output_dict=True,
                zero_division=0
            )

            pd.DataFrame(dataset_report).transpose().to_csv(
                OUTPUT_DIR /
                f"{model_name}_{dataset_name}_report.csv"
            )

            # Dataset-specific confusion matrix
            dataset_cm = confusion_matrix(
                y_dataset,
                pred_dataset,
                labels=SHARED_EMOTIONS
            )

            pd.DataFrame(
                dataset_cm,
                index=SHARED_EMOTIONS,
                columns=SHARED_EMOTIONS
            ).to_csv(
                OUTPUT_DIR /
                f"{model_name}_{dataset_name}_confusion_matrix.csv"
            )

        # Save predictions
        dataset_predictions.to_csv(
            OUTPUT_DIR / f"{model_name}_predictions.csv",
            index=False
        )

        # Save trained model
        joblib.dump(
            model,
            OUTPUT_DIR / f"{model_name}_combined.joblib"
        )

    # --------------------------------------------------------
    # 5. SAVE FINAL RESULTS
    # --------------------------------------------------------

    overall_df = pd.DataFrame(overall_results)

    dataset_df = pd.DataFrame(dataset_results_all)

    overall_df.to_csv(
        OUTPUT_DIR / "combined_results.csv",
        index=False
    )

    dataset_df.to_csv(
        OUTPUT_DIR / "combined_dataset_results.csv",
        index=False
    )

    print("\n" + "=" * 55)
    print("FINAL OVERALL RESULTS")
    print("=" * 55)

    print(overall_df.to_string(index=False))

    print("\n" + "=" * 55)
    print("FINAL DATASET-SPECIFIC RESULTS")
    print("=" * 55)

    print(dataset_df.to_string(index=False))

    print(f"\nAll results saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
