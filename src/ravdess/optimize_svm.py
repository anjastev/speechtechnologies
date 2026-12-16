
from pathlib import Path
import json

import joblib
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)


# --------------------------------------------------
# 1. Paths and configuration
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = (
    ROOT_DIR / "data" / "processed" / "RAVDESS"
    / "common_features.csv"
)

MODEL_OUTPUT = (
    ROOT_DIR / "models" / "ravdess_common_svm_optimized.joblib"
)

RESULTS_DIR = ROOT_DIR / "data" / "processed" / "RAVDESS"
METRICS_OUTPUT = RESULTS_DIR / "optimized_svm_metrics.json"
REPORT_OUTPUT = RESULTS_DIR / "optimized_svm_classification_report.csv"
CONFUSION_OUTPUT = RESULTS_DIR / "optimized_svm_confusion_matrix.csv"
GRID_OUTPUT = RESULTS_DIR / "optimized_svm_grid_search.csv"


# --------------------------------------------------
# 2. Load dataset
# --------------------------------------------------

def load_data():
    print("Loading RAVDESS common features...")

    data = pd.read_csv(DATA_PATH)

    feature_columns = [
        column for column in data.columns
        if column.endswith("_mean") or column.endswith("_std")
    ]

    X = data[feature_columns]
    y = data["emotion"]
    groups = data["actor_id"]

    print(f"Total recordings: {len(data)}")
    print(f"Number of features: {len(feature_columns)}")
    print(f"Number of actors: {groups.nunique()}")
    print(f"Emotion classes: {sorted(y.unique())}")

    return data, X, y, groups, feature_columns


# --------------------------------------------------
# 3. Recreate original actor-independent split
# --------------------------------------------------

def create_train_test_split(X, y, groups):
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=42
    )

    train_indices, test_indices = next(
        splitter.split(X, y, groups)
    )

    X_train = X.iloc[train_indices]
    X_test = X.iloc[test_indices]

    y_train = y.iloc[train_indices]
    y_test = y.iloc[test_indices]

    groups_train = groups.iloc[train_indices]
    groups_test = groups.iloc[test_indices]

    print("\nOriginal actor-independent split:")
    print(f"Training recordings: {len(X_train)}")
    print(f"Testing recordings: {len(X_test)}")
    print(f"Training actors: {groups_train.nunique()}")
    print(f"Testing actors: {groups_test.nunique()}")

    assert set(groups_train).isdisjoint(set(groups_test)), (
        "Data leakage detected: an actor appears in both sets."
    )

    return (
        X_train, X_test,
        y_train, y_test,
        groups_train
    )


# --------------------------------------------------
# 4. Build SVM pipeline and parameter grid
# --------------------------------------------------

def optimize_model(X_train, y_train, groups_train):
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("svc", SVC(
            kernel="rbf",
            class_weight="balanced"
        ))
    ])

    parameter_grid = {
        "svc__C": [0.1, 1, 3, 10, 30, 100],
        "svc__gamma": [
            "scale",
            "auto",
            0.001,
            0.01,
            0.1
        ]
    }

    cross_validation = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=parameter_grid,
        scoring="f1_macro",
        cv=cross_validation,
        n_jobs=-1,
        verbose=2,
        refit=True
    )

    print("\nStarting SVM Grid Search...")
    print("Optimization metric: Macro F1")
    print("Cross-validation: StratifiedGroupKFold")
    print("Number of folds: 5")

    grid_search.fit(
        X_train,
        y_train,
        groups=groups_train
    )

    print("\nBest parameters:")
    print(grid_search.best_params_)

    print(
        f"Best cross-validation Macro F1: "
        f"{grid_search.best_score_:.4f}"
    )

    return grid_search


# --------------------------------------------------
# 5. Evaluate optimized model on held-out actors
# --------------------------------------------------

def evaluate_model(model, X_test, y_test, labels):
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            y_test,
            predictions,
            labels=labels,
            average="macro",
            zero_division=0
        )
    )

    print("\nFinal test results:")
    print(f"Accuracy:         {accuracy:.4f}")
    print(f"Macro Precision:  {precision:.4f}")
    print(f"Macro Recall:     {recall:.4f}")
    print(f"Macro F1-score:   {f1:.4f}")

    report = classification_report(
        y_test,
        predictions,
        labels=labels,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()

    confusion = confusion_matrix(
        y_test,
        predictions,
        labels=labels
    )

    confusion_df = pd.DataFrame(
        confusion,
        index=labels,
        columns=labels
    )

    metrics = {
        "dataset": "RAVDESS",
        "accuracy": float(accuracy),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1)
    }

    return metrics, report_df, confusion_df


# --------------------------------------------------
# 6. Save model and experiment results
# --------------------------------------------------

def save_results(
    grid_search,
    metrics,
    report_df,
    confusion_df,
    feature_columns,
    labels
):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    model_bundle = {
        "model": grid_search.best_estimator_,
        "feature_columns": feature_columns,
        "labels": labels,
        "dataset": "RAVDESS",
        "best_params": grid_search.best_params_,
        "cv_macro_f1": grid_search.best_score_
    }

    joblib.dump(model_bundle, MODEL_OUTPUT)

    with open(METRICS_OUTPUT, "w", encoding="utf-8") as file:
        json.dump(
            {
                **metrics,
                "best_params": grid_search.best_params_,
                "cv_macro_f1": float(grid_search.best_score_)
            },
            file,
            indent=4
        )

    report_df.to_csv(REPORT_OUTPUT)
    confusion_df.to_csv(CONFUSION_OUTPUT)

    grid_results = pd.DataFrame(grid_search.cv_results_)
    grid_results = grid_results.sort_values(
        by="rank_test_score"
    )
    grid_results.to_csv(GRID_OUTPUT, index=False)

    print("\nFiles saved:")
    print(f"Optimized model: {MODEL_OUTPUT}")
    print(f"Metrics: {METRICS_OUTPUT}")
    print(f"Classification report: {REPORT_OUTPUT}")
    print(f"Confusion matrix: {CONFUSION_OUTPUT}")
    print(f"Grid search results: {GRID_OUTPUT}")


# --------------------------------------------------
# 7. Main
# --------------------------------------------------

def main():
    data, X, y, groups, feature_columns = load_data()

    (
        X_train,
        X_test,
        y_train,
        y_test,
        groups_train
    ) = create_train_test_split(X, y, groups)

    grid_search = optimize_model(
        X_train,
        y_train,
        groups_train
    )

    labels = sorted(y.unique())

    metrics, report_df, confusion_df = evaluate_model(
        grid_search.best_estimator_,
        X_test,
        y_test,
        labels
    )

    save_results(
        grid_search,
        metrics,
        report_df,
        confusion_df,
        feature_columns,
        labels
    )

    print("\nRAVDESS SVM optimization completed successfully.")


if __name__ == "__main__":
    main()
