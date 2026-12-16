
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[3]

TEST_PATH = ROOT / "data/processed/MAS/splits/test.csv"

MODEL_PATH = ROOT / "models/mas_stress_svm_tuned.joblib"

REPORT_DIR = ROOT / "data/processed/MAS/reports/phase4"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

REPORT_PATH = REPORT_DIR / "tuned_svm_evaluation.txt"


# ============================================================
# LOAD TEST DATA
# ============================================================

print("=" * 65)
print("TUNED SVM - TEST EVALUATION")
print("=" * 65)

test_df = pd.read_csv(TEST_PATH)

metadata_columns = ["filename", "source_video", "target"]

X_test = test_df.drop(columns=metadata_columns)
y_test = test_df["target"].astype(str)


# ============================================================
# DATA VALIDATION
# ============================================================

print("\n--- DATA VALIDATION ---")

if X_test.shape[1] != 63:
    raise ValueError(
        f"Expected 63 features, found {X_test.shape[1]}"
    )

if not X_test.columns.is_unique:
    raise ValueError("Duplicate feature columns detected.")

if X_test.isna().any().any():
    raise ValueError("Missing values detected.")

if not np.isfinite(X_test.to_numpy()).all():
    raise ValueError("Infinite values detected.")

print("Feature validation passed!")
print("Test samples:", len(X_test))
print("Test source videos:", test_df["source_video"].nunique())
print("Number of features:", X_test.shape[1])


# ============================================================
# LOAD TUNED MODEL
# ============================================================

model = joblib.load(MODEL_PATH)

if hasattr(model, "feature_names_in_"):
    if list(model.feature_names_in_) != list(X_test.columns):
        raise ValueError(
            "Test feature columns do not match model training columns."
        )

print("\nTuned model loaded successfully.")


# ============================================================
# PREDICTION
# ============================================================

predictions = model.predict(X_test)


# ============================================================
# EVALUATION
# ============================================================

accuracy = accuracy_score(y_test, predictions)

macro_f1 = f1_score(
    y_test,
    predictions,
    average="macro"
)

report = classification_report(
    y_test,
    predictions,
    labels=["no_stress", "stress"],
    zero_division=0
)

matrix = confusion_matrix(
    y_test,
    predictions,
    labels=["no_stress", "stress"]
)


# ============================================================
# DISPLAY RESULTS
# ============================================================

print("\n--- EVALUATION RESULTS ---")

print("Accuracy:", round(accuracy, 4))
print("Macro F1:", round(macro_f1, 4))

print("\nCLASSIFICATION REPORT")
print(report)

print("CONFUSION MATRIX")
print("Rows = Actual, Columns = Predicted")
print(matrix)


# ============================================================
# SAVE REPORT
# ============================================================

with open(REPORT_PATH, "w", encoding="utf-8") as file:

    file.write("TUNED SVM - TEST EVALUATION\n\n")

    file.write(f"Test samples: {len(X_test)}\n")
    file.write(f"Features: {X_test.shape[1]}\n")

    file.write(f"Accuracy: {accuracy:.4f}\n")
    file.write(f"Macro F1: {macro_f1:.4f}\n\n")

    file.write("Classification Report:\n")
    file.write(report)

    file.write("\nConfusion Matrix:\n")
    file.write(str(matrix))


print("\nReport saved:", REPORT_PATH)
print("\nEvaluation completed successfully!")
