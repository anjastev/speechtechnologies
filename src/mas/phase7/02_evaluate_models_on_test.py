
import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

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
    roc_auc_score,
    confusion_matrix,
    classification_report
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

MODEL_DIR = ROOT / "models" / "mas" / "phase7"
REPORT_DIR = ROOT / "reports" / "mas" / "phase7"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

LABELS = ["no_stress", "stress"]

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
print("MAS STRESS DETECTION - FINAL TEST EVALUATION")
print("=" * 70)

train_df = pd.read_csv(TRAIN_PATH, low_memory=False)
test_df = pd.read_csv(TEST_PATH, low_memory=False)

print("\n--- DATASET INFORMATION ---")
print("Training samples:", len(train_df))
print("Test samples:", len(test_df))


# ============================================================
# 3. PREPARE FEATURES AND LABELS
# ============================================================

feature_columns = [
    column
    for column in train_df.columns
    if column not in METADATA_COLUMNS
]

test_feature_columns = [
    column
    for column in test_df.columns
    if column not in METADATA_COLUMNS
]

if len(feature_columns) != 63:
    raise ValueError(
        f"Expected 63 features, found {len(feature_columns)}"
    )

if feature_columns != test_feature_columns:
    raise ValueError("Train and test feature columns do not match.")

X_train = train_df[feature_columns].copy()
y_train = train_df["target"].astype(str)

X_test = test_df[feature_columns].copy()
y_test = test_df["target"].astype(str)

train_groups = set(train_df["source_video"].astype(str))
test_groups = set(test_df["source_video"].astype(str))

if train_groups.intersection(test_groups):
    raise ValueError("Source video leakage detected!")

if X_train.isna().any().any() or X_test.isna().any().any():
    raise ValueError("Missing feature values detected.")

if not np.isfinite(X_train.to_numpy()).all():
    raise ValueError("Infinite values in training features.")

if not np.isfinite(X_test.to_numpy()).all():
    raise ValueError("Infinite values in test features.")

if set(y_train.unique()) != set(LABELS):
    raise ValueError("Unexpected training classes.")

if set(y_test.unique()) != set(LABELS):
    raise ValueError("Unexpected test classes.")

print("\n--- VALIDATION ---")
print("Audio features:", len(feature_columns))
print("Training videos:", len(train_groups))
print("Test videos:", len(test_groups))
print("Train/test video overlap: 0")
print("Missing feature values: 0")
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
# 5. TRAIN, PREDICT AND EVALUATE
# ============================================================

all_results = []
all_class_reports = []

for model_name, model in models.items():

    print("\n" + "=" * 70)
    print("MODEL:", model_name)
    print("=" * 70)

    # Train only on the training split.
    print("\nTraining model...")

    model.fit(X_train, y_train)

    print("Training completed.")

    # Predict test labels.
    y_pred = model.predict(X_test)

    # Obtain probability of the positive class: stress.
    stress_index = list(model.classes_).index("stress")

    y_prob = model.predict_proba(X_test)[:, stress_index]

    # Calculate evaluation metrics.
    metrics = {
        "model": model_name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision_stress": precision_score(
            y_test,
            y_pred,
            pos_label="stress",
            zero_division=0
        ),
        "recall_stress": recall_score(
            y_test,
            y_pred,
            pos_label="stress",
            zero_division=0
        ),
        "f1_stress": f1_score(
            y_test,
            y_pred,
            pos_label="stress",
            zero_division=0
        ),
        "precision_macro": precision_score(
            y_test,
            y_pred,
            average="macro",
            zero_division=0
        ),
        "recall_macro": recall_score(
            y_test,
            y_pred,
            average="macro",
            zero_division=0
        ),
        "f1_macro": f1_score(
            y_test,
            y_pred,
            average="macro",
            zero_division=0
        ),
        "roc_auc": roc_auc_score(
            (y_test == "stress").astype(int),
            y_prob
        )
    }

    all_results.append(metrics)

    # Print metrics.
    print("\n--- TEST METRICS ---")

    for metric_name, value in metrics.items():
        if metric_name != "model":
            print(f"{metric_name}: {value:.4f}")

    # Classification report.
    report = classification_report(
        y_test,
        y_pred,
        labels=LABELS,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()

    report_filename = (
        model_name.lower()
        .replace(" ", "_")
        .replace("/", "_")
        + "_classification_report.csv"
    )

    report_df.to_csv(
        REPORT_DIR / report_filename,
        index=True
    )

    # Store class-level report in combined results.
    for class_name in LABELS:
        all_class_reports.append({
            "model": model_name,
            "class": class_name,
            "precision": report[class_name]["precision"],
            "recall": report[class_name]["recall"],
            "f1_score": report[class_name]["f1-score"],
            "support": report[class_name]["support"]
        })

    # Confusion matrix.
    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=LABELS
    )

    cm_df = pd.DataFrame(
        cm,
        index=[f"actual_{label}" for label in LABELS],
        columns=[f"predicted_{label}" for label in LABELS]
    )

    cm_filename = (
        model_name.lower()
        .replace(" ", "_")
        .replace("/", "_")
        + "_confusion_matrix.csv"
    )

    cm_df.to_csv(
        REPORT_DIR / cm_filename
    )

    print("\nConfusion Matrix:")
    print(cm_df)

    # Save model.
    model_filename = (
        model_name.lower()
        .replace(" ", "_")
        .replace("/", "_")
        + ".joblib"
    )

    model_path = MODEL_DIR / model_filename

    joblib.dump(model, model_path)

    # Save model metadata.
    metadata = {
        "model_name": model_name,
        "dataset": "MAS",
        "training_samples": len(train_df),
        "test_samples": len(test_df),
        "training_source_videos": len(train_groups),
        "test_source_videos": len(test_groups),
        "number_of_features": len(feature_columns),
        "feature_columns": feature_columns,
        "classes": list(model.classes_),
        "positive_class": "stress",
        "training_file": str(TRAIN_PATH),
        "test_file": str(TEST_PATH),
        "test_set_used_for_training": False,
        "evaluation_metrics": metrics
    }

    metadata_path = MODEL_DIR / (
        model_filename.replace(".joblib", "_metadata.json")
    )

    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(
            metadata,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nSaved model:", model_path)


# ============================================================
# 6. SAVE COMPARISON RESULTS
# ============================================================

results_df = pd.DataFrame(all_results)

results_df = results_df.sort_values(
    by="f1_macro",
    ascending=False
)

results_path = REPORT_DIR / "three_model_test_comparison.csv"

results_df.to_csv(
    results_path,
    index=False
)

class_reports_df = pd.DataFrame(all_class_reports)

class_reports_path = (
    REPORT_DIR / "three_model_classification_reports.csv"
)

class_reports_df.to_csv(
    class_reports_path,
    index=False
)


# ============================================================
# 7. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("FINAL TEST SET COMPARISON")
print("=" * 70)

summary_columns = [
    "model",
    "accuracy",
    "precision_stress",
    "recall_stress",
    "f1_stress",
    "f1_macro",
    "roc_auc"
]

print(
    results_df[summary_columns].to_string(index=False)
)

print("\n--- SAVED REPORTS ---")
print("Test comparison:", results_path)
print("Class reports:", class_reports_path)
print("Model directory:", MODEL_DIR)

print("\nFinal test evaluation completed successfully.")
