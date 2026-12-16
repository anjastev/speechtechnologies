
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
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)


# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    ROOT / "data" / "processed" / "CREMA-D" / "common_features.csv"
)

OUTPUT_DIR = ROOT / "data" / "processed" / "CREMA-D"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "cremad_common_svm_optimized.joblib"


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

print("Loading CREMA-D dataset...")

df = pd.read_csv(DATA_PATH)

feature_columns = [
    column
    for column in df.columns
    if column.endswith("_mean") or column.endswith("_std")
]

X = df[feature_columns]
y = df["emotion"]
groups = df["actor_id"]

labels = sorted(y.unique())

print(f"Dataset shape: {df.shape}")
print(f"Number of recordings: {len(df)}")
print(f"Number of actors: {groups.nunique()}")
print(f"Number of features: {len(feature_columns)}")
print(f"Emotion classes: {labels}")


# --------------------------------------------------
# 3. ACTOR-INDEPENDENT TRAIN/TEST SPLIT
# --------------------------------------------------

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42,
)

train_indices, test_indices = next(
    splitter.split(X, y, groups=groups)
)

X_train = X.iloc[train_indices]
X_test = X.iloc[test_indices]

y_train = y.iloc[train_indices]
y_test = y.iloc[test_indices]

train_groups = groups.iloc[train_indices]
test_groups = groups.iloc[test_indices]

assert set(train_groups).isdisjoint(set(test_groups)), (
    "Actor overlap detected between training and test data!"
)

print("\nData split:")
print(f"Training recordings: {len(X_train)}")
print(f"Testing recordings: {len(X_test)}")
print(f"Training actors: {train_groups.nunique()}")
print(f"Testing actors: {test_groups.nunique()}")


# --------------------------------------------------
# 4. SVM PIPELINE
# --------------------------------------------------

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    (
        "svc",
        SVC(
            kernel="rbf",
            class_weight="balanced",
        ),
    ),
])


# --------------------------------------------------
# 5. GRID SEARCH PARAMETERS
# --------------------------------------------------

param_grid = {
    "svc__C": [0.1, 1, 3, 10, 30, 100],
    "svc__gamma": ["scale", "auto", 0.001, 0.01, 0.1],
}

cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42,
)


# --------------------------------------------------
# 6. GRID SEARCH
# --------------------------------------------------

print("\nStarting Grid Search...")
print("Testing 30 parameter combinations.")

grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    scoring="f1_macro",
    cv=cv,
    n_jobs=-1,
    verbose=2,
    refit=True,
)

grid_search.fit(
    X_train,
    y_train,
    groups=train_groups,
)

best_model = grid_search.best_estimator_

print("\nBest parameters:")
print(grid_search.best_params_)

print(
    f"Best CV Macro F1: "
    f"{grid_search.best_score_:.4f}"
)


# --------------------------------------------------
# 7. EVALUATION ON HELD-OUT ACTORS
# --------------------------------------------------

print("\nEvaluating optimized model on test actors...")

predictions = best_model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

macro_precision = precision_score(
    y_test,
    predictions,
    labels=labels,
    average="macro",
    zero_division=0,
)

macro_recall = recall_score(
    y_test,
    predictions,
    labels=labels,
    average="macro",
    zero_division=0,
)

macro_f1 = f1_score(
    y_test,
    predictions,
    labels=labels,
    average="macro",
    zero_division=0,
)

print("\nOptimized SVM results:")
print(f"Accuracy: {accuracy:.4f}")
print(f"Macro Precision: {macro_precision:.4f}")
print(f"Macro Recall: {macro_recall:.4f}")
print(f"Macro F1: {macro_f1:.4f}")


# --------------------------------------------------
# 8. CLASSIFICATION REPORT
# --------------------------------------------------

report = classification_report(
    y_test,
    predictions,
    labels=labels,
    output_dict=True,
    zero_division=0,
)

report_df = pd.DataFrame(report).transpose()

report_df.to_csv(
    OUTPUT_DIR / "optimized_svm_classification_report.csv"
)


# --------------------------------------------------
# 9. CONFUSION MATRIX
# --------------------------------------------------

cm = confusion_matrix(
    y_test,
    predictions,
    labels=labels,
)

cm_df = pd.DataFrame(
    cm,
    index=labels,
    columns=labels,
)

cm_df.index.name = "true_emotion"

cm_df.to_csv(
    OUTPUT_DIR / "optimized_svm_confusion_matrix.csv"
)


# --------------------------------------------------
# 10. SAVE GRID SEARCH RESULTS
# --------------------------------------------------

grid_results = pd.DataFrame(grid_search.cv_results_)

grid_results = grid_results.sort_values(
    by="rank_test_score"
)

grid_results.to_csv(
    OUTPUT_DIR / "optimized_svm_grid_search.csv",
    index=False,
)


# --------------------------------------------------
# 11. SAVE METRICS
# --------------------------------------------------

metrics = {
    "dataset": "CREMA-D",
    "train_recordings": int(len(X_train)),
    "test_recordings": int(len(X_test)),
    "train_actors": int(train_groups.nunique()),
    "test_actors": int(test_groups.nunique()),
    "features": int(len(feature_columns)),
    "best_params": grid_search.best_params_,
    "best_cv_macro_f1": float(grid_search.best_score_),
    "accuracy": float(accuracy),
    "macro_precision": float(macro_precision),
    "macro_recall": float(macro_recall),
    "macro_f1": float(macro_f1),
}

with open(
    OUTPUT_DIR / "optimized_svm_metrics.json",
    "w",
    encoding="utf-8",
) as file:
    json.dump(metrics, file, indent=4)


# --------------------------------------------------
# 12. SAVE OPTIMIZED MODEL
# --------------------------------------------------

model_bundle = {
    "model": best_model,
    "feature_columns": feature_columns,
    "labels": labels,
    "dataset": "CREMA-D",
    "best_params": grid_search.best_params_,
    "cv_macro_f1": float(grid_search.best_score_),
}

joblib.dump(model_bundle, MODEL_PATH)


# --------------------------------------------------
# 13. FINAL OUTPUT
# --------------------------------------------------

print("\n" + "=" * 55)
print("CREMA-D SVM OPTIMIZATION COMPLETED")
print("=" * 55)

print(f"Accuracy: {accuracy:.4f}")
print(f"Macro Precision: {macro_precision:.4f}")
print(f"Macro Recall: {macro_recall:.4f}")
print(f"Macro F1: {macro_f1:.4f}")

print("\nSaved optimized model:")
print(MODEL_PATH)

print("\nSaved evaluation files:")
print(OUTPUT_DIR)

print("\nOptimization completed successfully!")
