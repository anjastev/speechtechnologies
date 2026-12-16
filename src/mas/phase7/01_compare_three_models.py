
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)


# ============================================================
# 1. PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[3]

TRAIN_PATH = (
    ROOT / "data" / "processed" / "MAS"
    / "mas_train_group_split.csv"
)

TEST_PATH = (
    ROOT / "data" / "processed" / "MAS"
    / "mas_test_group_split.csv"
)

REPORT_DIR = ROOT / "reports" / "mas" / "phase7"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
N_SPLITS = 5

METADATA_COLUMNS = [
    "dataset_source",
    "label_type",
    "stress_label",
    "stress_score",
    "target",
    "split",
    "session",
    "participant",
    "recording_id",
    "filename",
    "audio_filename",
    "audio_file",
    "source_video",
    "annotation_file",
    "window_index",
    "start_sec",
    "end_sec",
    "window_size",
    "recording_duration",
    "fused_mean",
    "fused_min",
    "fused_max",
    "fused_std"
]


# ============================================================
# 2. LOAD DATA
# ============================================================

print("=" * 70)
print("MAS STRESS DETECTION - THREE MODEL COMPARISON")
print("=" * 70)

train_df = pd.read_csv(TRAIN_PATH, low_memory=False)
test_df = pd.read_csv(TEST_PATH, low_memory=False)

print("\n--- DATASET INFORMATION ---")
print("Train samples:", len(train_df))
print("Test samples:", len(test_df))

print("\nTrain labels:")
print(train_df["target"].value_counts())

print("\nTest labels:")
print(test_df["target"].value_counts())


# ============================================================
# 3. IDENTIFY FEATURES
# ============================================================

feature_columns = [
    column
    for column in train_df.columns
    if column not in METADATA_COLUMNS
]

if len(feature_columns) != 63:
    raise ValueError(
        f"Expected 63 audio features, found {len(feature_columns)}"
    )

if feature_columns != [
    column for column in test_df.columns
    if column not in METADATA_COLUMNS
]:
    raise ValueError("Train and test feature columns do not match.")

X_train = train_df[feature_columns].copy()
y_train = train_df["target"].astype(str)
groups = train_df["source_video"].astype(str)

X_test = test_df[feature_columns].copy()
y_test = test_df["target"].astype(str)

test_groups = set(test_df["source_video"].astype(str))
train_groups = set(groups)

if train_groups.intersection(test_groups):
    raise ValueError("Source video leakage detected!")

if set(y_train.unique()) != {"stress", "no_stress"}:
    raise ValueError("Unexpected training labels.")

if set(y_test.unique()) != {"stress", "no_stress"}:
    raise ValueError("Unexpected test labels.")

if X_train.isna().any().any() or X_test.isna().any().any():
    raise ValueError("Missing feature values detected.")

if not np.isfinite(X_train.to_numpy()).all():
    raise ValueError("Infinite values in training features.")

if not np.isfinite(X_test.to_numpy()).all():
    raise ValueError("Infinite values in test features.")

print("\n--- FEATURE VALIDATION ---")
print("Number of audio features:", len(feature_columns))
print("Unique training videos:", len(train_groups))
print("Unique test videos:", len(test_groups))
print("Train/test video overlap: 0")
print("Feature validation: PASSED")


# ============================================================
# 4. DEFINE MODELS
# ============================================================

models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            C=1.0,
            max_iter=3000,
            random_state=RANDOM_STATE
        ))
    ]),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),

    "SVM": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            probability=True,
            random_state=RANDOM_STATE
        ))
    ])
}


# ============================================================
# 5. GROUP-AWARE CROSS-VALIDATION
# ============================================================

cv = StratifiedGroupKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)

folds = list(cv.split(X_train, y_train, groups))

# Verify that every fold contains both classes.
for fold_number, (train_idx, val_idx) in enumerate(folds, start=1):
    if len(set(y_train.iloc[train_idx])) < 2:
        raise ValueError(
            f"Training fold {fold_number} contains only one class."
        )

    if len(set(y_train.iloc[val_idx])) < 2:
        raise ValueError(
            f"Validation fold {fold_number} contains only one class."
        )

    fold_train_groups = set(groups.iloc[train_idx])
    fold_val_groups = set(groups.iloc[val_idx])

    if fold_train_groups.intersection(fold_val_groups):
        raise ValueError(
            f"Group leakage in fold {fold_number}."
        )

print("\n--- CROSS-VALIDATION ---")
print("Strategy: StratifiedGroupKFold")
print("Number of folds:", N_SPLITS)
print("Grouping variable: source_video")


# ============================================================
# 6. TRAIN AND EVALUATE EACH MODEL
# ============================================================

results = []

for model_name, model in models.items():

    print("\n" + "=" * 70)
    print("MODEL:", model_name)
    print("=" * 70)

    fold_results = []

    for fold_number, (train_idx, val_idx) in enumerate(
        folds,
        start=1
    ):

        X_fold_train = X_train.iloc[train_idx]
        y_fold_train = y_train.iloc[train_idx]

        X_fold_val = X_train.iloc[val_idx]
        y_fold_val = y_train.iloc[val_idx]

        current_model = clone(model)

        current_model.fit(
            X_fold_train,
            y_fold_train
        )

        predictions = current_model.predict(X_fold_val)

        probabilities = current_model.predict_proba(
            X_fold_val
        )[:, list(current_model.classes_).index("stress")]

        metrics = {
            "accuracy": accuracy_score(
                y_fold_val,
                predictions
            ),
            "precision_stress": precision_score(
                y_fold_val,
                predictions,
                pos_label="stress",
                zero_division=0
            ),
            "recall_stress": recall_score(
                y_fold_val,
                predictions,
                pos_label="stress",
                zero_division=0
            ),
            "f1_stress": f1_score(
                y_fold_val,
                predictions,
                pos_label="stress",
                zero_division=0
            ),
            "f1_macro": f1_score(
                y_fold_val,
                predictions,
                average="macro",
                zero_division=0
            ),
            "roc_auc": roc_auc_score(
                (y_fold_val == "stress").astype(int),
                probabilities
            )
        }

        fold_results.append(metrics)

        print(
            f"Fold {fold_number}/{N_SPLITS} | "
            f"Accuracy: {metrics['accuracy']:.4f} | "
            f"Macro F1: {metrics['f1_macro']:.4f} | "
            f"Stress F1: {metrics['f1_stress']:.4f} | "
            f"ROC-AUC: {metrics['roc_auc']:.4f}"
        )

    # Aggregate fold metrics.
    result = {"model": model_name}

    metric_names = [
        "accuracy",
        "precision_stress",
        "recall_stress",
        "f1_stress",
        "f1_macro",
        "roc_auc"
    ]

    for metric_name in metric_names:
        values = [
            fold[metric_name]
            for fold in fold_results
        ]

        result[f"{metric_name}_mean"] = np.mean(values)
        result[f"{metric_name}_std"] = np.std(values)

    results.append(result)

    print("\nMean Macro F1:", round(result["f1_macro_mean"], 4))
    print("Mean Stress F1:", round(result["f1_stress_mean"], 4))
    print("Mean ROC-AUC:", round(result["roc_auc_mean"], 4))


# ============================================================
# 7. SAVE RESULTS
# ============================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="f1_macro_mean",
    ascending=False
)

output_path = REPORT_DIR / "three_model_cv_comparison.csv"

results_df.to_csv(
    output_path,
    index=False
)

print("\n" + "=" * 70)
print("FINAL MODEL COMPARISON")
print("=" * 70)

print(
    results_df[
        [
            "model",
            "accuracy_mean",
            "f1_macro_mean",
            "f1_stress_mean",
            "precision_stress_mean",
            "recall_stress_mean",
            "roc_auc_mean"
        ]
    ].to_string(index=False)
)

print("\nResults saved to:")
print(output_path)

print("\nCross-validation completed successfully.")
