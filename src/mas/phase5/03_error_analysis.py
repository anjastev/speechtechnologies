
import pandas as pd
from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    f1_score
)


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

TRAIN_PATH = (
    PROJECT_ROOT / "data" / "processed" / "MAS"
    / "splits" / "train.csv"
)

REPORT_DIR = (
    PROJECT_ROOT / "data" / "processed" / "MAS"
    / "reports" / "phase5"
)

REPORT_DIR.mkdir(parents=True, exist_ok=True)

PREDICTIONS_PATH = REPORT_DIR / "oof_predictions.csv"
SOURCE_ERRORS_PATH = REPORT_DIR / "source_video_errors.csv"


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 65)
print("PHASE 5.3 - ERROR ANALYSIS")
print("=" * 65)

train = pd.read_csv(TRAIN_PATH)

metadata_columns = ["filename", "source_video", "target"]

X = train.drop(columns=metadata_columns)
y = train["target"].astype(str)
groups = train["source_video"].astype(str)


# ============================================================
# VALIDATION
# ============================================================

assert len(X) == len(y) == len(groups)
assert X.shape[1] == 63
assert X.columns.is_unique
assert not X.isna().any().any()
assert not X.isin([float("inf"), float("-inf")]).any().any()

print("\nData validation passed!")
print("Training samples:", len(X))
print("Source videos:", groups.nunique())
print("Features:", X.shape[1])


# ============================================================
# SELECT MODEL
# ============================================================

model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        C=1,
        max_iter=3000,
        class_weight=None
    ))
])


# ============================================================
# GROUP-AWARE OUT-OF-FOLD PREDICTIONS
# ============================================================

cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

print("\nGenerating out-of-fold predictions...")

predictions = cross_val_predict(
    model,
    X,
    y,
    groups=groups,
    cv=cv,
    method="predict",
    n_jobs=-1
)


# ============================================================
# OVERALL EVALUATION
# ============================================================

print("\n--- OVERALL OOF RESULTS ---")

print("Accuracy:", round(accuracy_score(y, predictions), 4))
print("Macro F1:", round(f1_score(y, predictions, average="macro"), 4))

print("\nCLASSIFICATION REPORT")

print(classification_report(
    y,
    predictions,
    labels=["no_stress", "stress"],
    zero_division=0
))

print("\nCONFUSION MATRIX")
print("Rows = Actual, Columns = Predicted")

cm = confusion_matrix(
    y,
    predictions,
    labels=["no_stress", "stress"]
)

print(cm)


# ============================================================
# SAVE INDIVIDUAL PREDICTIONS
# ============================================================

prediction_df = pd.DataFrame({
    "filename": train["filename"],
    "source_video": train["source_video"],
    "actual": y,
    "predicted": predictions
})

prediction_df["correct"] = (
    prediction_df["actual"] == prediction_df["predicted"]
)

prediction_df.to_csv(PREDICTIONS_PATH, index=False)


# ============================================================
# ANALYZE ERRORS
# ============================================================

errors = prediction_df[
    prediction_df["correct"] == False
].copy()

print("\n--- ERROR SUMMARY ---")

print("Total samples:", len(prediction_df))
print("Correct predictions:", prediction_df["correct"].sum())
print("Incorrect predictions:", len(errors))
print(
    "Error rate:",
    round(len(errors) / len(prediction_df), 4)
)

print("\nIncorrect predictions by type:")

print(
    errors.groupby(["actual", "predicted"])
    .size()
    .rename("count")
)


# ============================================================
# SOURCE VIDEO ERROR ANALYSIS
# ============================================================

source_summary = (
    prediction_df
    .groupby("source_video")
    .agg(
        total_clips=("filename", "count"),
        incorrect_clips=("correct", lambda x: (~x).sum())
    )
    .reset_index()
)

source_summary["error_rate"] = (
    source_summary["incorrect_clips"]
    / source_summary["total_clips"]
)

source_summary = source_summary.sort_values(
    by=["error_rate", "total_clips"],
    ascending=[False, False]
)

source_summary.to_csv(SOURCE_ERRORS_PATH, index=False)

print("\n--- SOURCE VIDEO ERROR ANALYSIS ---")

print("Sources analyzed:", len(source_summary))
print("Sources with at least one error:",
      (source_summary["incorrect_clips"] > 0).sum())

print("\nTop 10 sources by error rate:")

print(source_summary.head(10).to_string(index=False))


# ============================================================
# SAVE OUTPUTS
# ============================================================

print("\nPredictions saved to:")
print(PREDICTIONS_PATH)

print("\nSource error analysis saved to:")
print(SOURCE_ERRORS_PATH)

print("\nPhase 5.3 completed successfully!")
