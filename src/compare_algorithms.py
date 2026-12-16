
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)


# --------------------------------------------------
# PATHS AND SETTINGS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATASETS = {
    "RAVDESS": {
        "data_dir": ROOT / "data" / "processed" / "RAVDESS",
        "svm_C": 3,
        "svm_gamma": 0.01,
    },
    "CREMA-D": {
        "data_dir": ROOT / "data" / "processed" / "CREMA-D",
        "svm_C": 3,
        "svm_gamma": "scale",
    },
}

METADATA_COLUMNS = {
    "filename",
    "file_path",
    "audio_path",
    "emotion",
    "emotion_code",
    "intensity",
    "actor_id",
    "sentence",
    "statement",
    "repetition",
    "gender",
}

RANDOM_STATE = 42


# --------------------------------------------------
# MODEL DEFINITIONS
# --------------------------------------------------

def create_models(svm_C, svm_gamma):

    return {
        "SVM": Pipeline([
            ("scaler", StandardScaler()),
            (
                "classifier",
                SVC(
                    kernel="rbf",
                    C=svm_C,
                    gamma=svm_gamma,
                    class_weight="balanced"
                )
            )
        ]),

        "Random_Forest": RandomForestClassifier(
            n_estimators=300,
            max_features="sqrt",
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),

        "Logistic_Regression": Pipeline([
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=3000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE
                )
            )
        ])
    }


# --------------------------------------------------
# DATASET EVALUATION
# --------------------------------------------------

def evaluate_dataset(dataset_name, settings):

    data_dir = settings["data_dir"]
    extended_file = data_dir / "extended_features.csv"

    output_dir = data_dir / "algorithm_comparison"
    output_dir.mkdir(parents=True, exist_ok=True)

    if not extended_file.exists():
        raise FileNotFoundError(
            f"Missing file: {extended_file}"
        )

    df = pd.read_csv(extended_file)

    print("\n" + "=" * 60)
    print(f"DATASET: {dataset_name}")
    print("=" * 60)

    print("Dataset shape:", df.shape)

    required_columns = {
        "filename",
        "emotion",
        "actor_id"
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    df = df.sort_values("filename").reset_index(drop=True)

    feature_columns = [
        column
        for column in df.select_dtypes(include=np.number).columns
        if column not in METADATA_COLUMNS
    ]

    X = df[feature_columns].copy()
    y = df["emotion"]
    groups = df["actor_id"]

    print("Number of features:", len(feature_columns))
    print("Number of recordings:", len(df))
    print("Number of actors:", groups.nunique())
    print("Classes:", sorted(y.unique()))

    if len(feature_columns) != 105:
        raise ValueError(
            f"Expected 105 features, found {len(feature_columns)}"
        )

    if X.isnull().any().any():
        raise ValueError("Missing feature values detected.")

    # Same actor-independent split for all three algorithms
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=RANDOM_STATE
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups=groups)
    )

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    train_actors = set(groups.iloc[train_idx])
    test_actors = set(groups.iloc[test_idx])

    if train_actors.intersection(test_actors):
        raise ValueError("Actor leakage detected.")

    print("\nTrain recordings:", len(train_idx))
    print("Test recordings:", len(test_idx))
    print("Train actors:", len(train_actors))
    print("Test actors:", len(test_actors))

    models = create_models(
        settings["svm_C"],
        settings["svm_gamma"]
    )

    results = []

    labels = sorted(y.unique())

    for model_name, model in models.items():

        print("\n" + "-" * 50)
        print("MODEL:", model_name)
        print("-" * 50)

        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)

        precision = precision_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0
        )

        recall = recall_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0
        )

        macro_f1 = f1_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0
        )

        print(f"Accuracy:        {accuracy:.4f}")
        print(f"Macro Precision: {precision:.4f}")
        print(f"Macro Recall:    {recall:.4f}")
        print(f"Macro F1:        {macro_f1:.4f}")

        print("\nClassification report:")
        print(
            classification_report(
                y_test,
                predictions,
                zero_division=0
            )
        )

        # Save confusion matrix
        cm = confusion_matrix(
            y_test,
            predictions,
            labels=labels
        )

        pd.DataFrame(
            cm,
            index=labels,
            columns=labels
        ).to_csv(
            output_dir / f"{model_name}_confusion_matrix.csv"
        )

        # Save classification report
        report = classification_report(
            y_test,
            predictions,
            output_dict=True,
            zero_division=0
        )

        pd.DataFrame(report).transpose().to_csv(
            output_dir / f"{model_name}_classification_report.csv"
        )

        # Save trained model
        joblib.dump(
            model,
            output_dir / f"{model_name}_model.joblib"
        )

        results.append({
            "dataset": dataset_name,
            "model": model_name,
            "number_of_features": len(feature_columns),
            "accuracy": accuracy,
            "macro_precision": precision,
            "macro_recall": recall,
            "macro_f1": macro_f1
        })

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        output_dir / "algorithm_comparison_results.csv",
        index=False
    )

    print("\nRESULTS FOR", dataset_name)
    print(results_df.to_string(index=False))

    return results_df


# --------------------------------------------------
# RUN BOTH DATASETS
# --------------------------------------------------

all_results = []

for dataset_name, settings in DATASETS.items():

    dataset_results = evaluate_dataset(
        dataset_name,
        settings
    )

    all_results.append(dataset_results)


# --------------------------------------------------
# FINAL COMPARISON
# --------------------------------------------------

final_results = pd.concat(
    all_results,
    ignore_index=True
)

final_output = (
    ROOT
    / "data"
    / "processed"
    / "algorithm_comparison_results.csv"
)

final_results.to_csv(
    final_output,
    index=False
)

print("\n" + "=" * 60)
print("FINAL ALGORITHM COMPARISON")
print("=" * 60)

print(
    final_results.sort_values(
        ["dataset", "macro_f1"],
        ascending=[True, False]
    ).to_string(index=False)
)

print("\nAll results saved to:")
print(final_output)
