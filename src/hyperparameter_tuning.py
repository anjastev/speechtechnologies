
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import (
    GroupShuffleSplit,
    StratifiedGroupKFold,
    RandomizedSearchCV
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    classification_report
)

from scipy.stats import loguniform, randint


ROOT = Path(__file__).resolve().parents[1]

DATASETS = ["RAVDESS", "CREMA-D"]

METADATA = {
    "filename", "file_path", "audio_path",
    "emotion", "emotion_code", "intensity",
    "actor_id", "sentence", "statement",
    "repetition", "gender"
}


def create_searches():

    svm = Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVC(
            kernel="rbf",
            class_weight="balanced"
        ))
    ])

    rf = RandomForestClassifier(
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    )

    lr = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            max_iter=4000,
            class_weight="balanced",
            random_state=42
        ))
    ])

    return {
        "SVM": (
            svm,
            {
                "model__C": loguniform(0.1, 100),
                "model__gamma": ["scale", "auto", 0.001, 0.01, 0.1]
            }
        ),
        "Random_Forest": (
            rf,
            {
                "n_estimators": [200, 300, 500],
                "max_depth": [None, 10, 20, 30],
                "min_samples_split": randint(2, 10),
                "min_samples_leaf": randint(1, 5),
                "max_features": ["sqrt", "log2"]
            }
        ),
        "Logistic_Regression": (
            lr,
            {
                "model__C": loguniform(0.001, 100)
            }
        )
    }


def run_dataset(dataset):

    data_dir = ROOT / "data" / "processed" / dataset
    df = pd.read_csv(data_dir / "extended_features.csv")

    feature_cols = [
        c for c in df.select_dtypes(include=np.number).columns
        if c not in METADATA
    ]

    X = df[feature_cols]
    y = df["emotion"]
    groups = df["actor_id"]

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=42
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups)
    )

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    train_groups = groups.iloc[train_idx]

    cv = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    output = data_dir / "hyperparameter_tuning"
    output.mkdir(exist_ok=True)

    all_results = []

    for model_name, (model, params) in create_searches().items():

        print("\n", "=" * 50)
        print(dataset, model_name)
        print("=" * 50)

        search = RandomizedSearchCV(
            estimator=model,
            param_distributions=params,
            n_iter=20,
            scoring="f1_macro",
            cv=cv,
            random_state=42,
            n_jobs=-1,
            verbose=1,
            refit=True
        )

        search.fit(
            X_train,
            y_train,
            groups=train_groups
        )

        predictions = search.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(
            y_test, predictions,
            average="macro", zero_division=0
        )
        recall = recall_score(
            y_test, predictions,
            average="macro", zero_division=0
        )
        macro_f1 = f1_score(
            y_test, predictions,
            average="macro", zero_division=0
        )

        print("Best parameters:", search.best_params_)
        print("CV Macro F1:", round(search.best_score_, 4))
        print("Test Accuracy:", round(accuracy, 4))
        print("Test Macro F1:", round(macro_f1, 4))

        print("\nClassification report:")
        print(classification_report(
            y_test, predictions, zero_division=0
        ))

        joblib.dump(
            search.best_estimator_,
            output / f"{model_name}_best_model.joblib"
        )

        pd.DataFrame(search.cv_results_).to_csv(
            output / f"{model_name}_cv_results.csv",
            index=False
        )

        all_results.append({
            "dataset": dataset,
            "model": model_name,
            "best_parameters": str(search.best_params_),
            "cv_macro_f1": search.best_score_,
            "test_accuracy": accuracy,
            "test_macro_precision": precision,
            "test_macro_recall": recall,
            "test_macro_f1": macro_f1
        })

    results_df = pd.DataFrame(all_results)

    results_df.to_csv(
        output / "tuning_summary.csv",
        index=False
    )

    print("\nFINAL RESULTS:")
    print(results_df.to_string(index=False))


for dataset in DATASETS:
    run_dataset(dataset)
