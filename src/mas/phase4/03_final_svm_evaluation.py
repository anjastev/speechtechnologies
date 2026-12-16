
import pandas as pd
import joblib

from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

ROOT = Path(__file__).resolve().parents[3]

TRAIN_PATH = ROOT / "data/processed/MAS/splits/train.csv"
TEST_PATH = ROOT / "data/processed/MAS/splits/test.csv"

OUTPUT_DIR = ROOT / "data/processed/MAS/reports/phase4"
MODEL_DIR = ROOT / "models"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)


import numpy as np

train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)

metadata_columns = ["filename", "source_video", "target"]

X_train = train_df.drop(columns=metadata_columns)
y_train = train_df["target"].astype(str)

X_test = test_df.drop(columns=metadata_columns)
y_test = test_df["target"].astype(str)

# ============================================================
# DATA VALIDATION
# ============================================================

print("\n--- DATA VALIDATION ---")

if X_train.shape[1] != 63:
    raise ValueError(
        f"Expected 63 training features, found {X_train.shape[1]}"
    )

if X_test.shape[1] != 63:
    raise ValueError(
        f"Expected 63 testing features, found {X_test.shape[1]}"
    )

if not X_train.columns.is_unique:
    raise ValueError("Duplicate training feature columns detected.")

if not X_test.columns.is_unique:
    raise ValueError("Duplicate testing feature columns detected.")

if list(X_train.columns) != list(X_test.columns):
    raise ValueError("Training and testing feature columns do not match.")

if X_train.isna().any().any() or X_test.isna().any().any():
    raise ValueError("Missing values detected.")

if not np.isfinite(X_train.to_numpy()).all():
    raise ValueError("Infinite values detected in training data.")

if not np.isfinite(X_test.to_numpy()).all():
    raise ValueError("Infinite values detected in testing data.")

if set(train_df["source_video"]) & set(test_df["source_video"]):
    raise ValueError("Source video leakage detected between train and test.")

print("Data validation passed!")
print("Training features:", X_train.shape[1])
print("Testing features:", X_test.shape[1])
print("Training clips:", len(X_train))
print("Testing clips:", len(X_test))
print("Training source videos:", train_df["source_video"].nunique())
print("Testing source videos:", test_df["source_video"].nunique())


# SVM pipeline
model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", SVC(
        kernel="rbf",
        C=1.0,
        random_state=42
    ))
])

print("=" * 60)
print("FINAL SVM EVALUATION")
print("=" * 60)

print(f"Training clips: {len(X_train)}")
print(f"Testing clips: {len(X_test)}")

# Train only on training data
model.fit(X_train, y_train)

# Evaluate on independent test data
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)
macro_f1 = f1_score(y_test, predictions, average="macro")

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

print("\nACCURACY:", round(accuracy, 4))
print("MACRO F1:", round(macro_f1, 4))

print("\nCLASSIFICATION REPORT")
print(report)

print("CONFUSION MATRIX")
print("Rows = Actual, Columns = Predicted")
print(matrix)

# Save trained model
model_path = MODEL_DIR / "mas_stress_svm.joblib"
joblib.dump(model, model_path)

# Save evaluation report
report_path = OUTPUT_DIR / "final_svm_evaluation.txt"

with open(report_path, "w", encoding="utf-8") as file:
    file.write("FINAL SVM EVALUATION\n\n")
    file.write(f"Training clips: {len(X_train)}\n")
    file.write(f"Testing clips: {len(X_test)}\n")
    file.write(f"Accuracy: {accuracy:.4f}\n")
    file.write(f"Macro F1: {macro_f1:.4f}\n\n")
    file.write(report)
    file.write("\nConfusion Matrix:\n")
    file.write(str(matrix))

print("\nModel saved:", model_path)
print("Report saved:", report_path)
