
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[3]

TRAIN_PATH = ROOT / "data/processed/MAS/splits/train.csv"

MODEL_DIR = ROOT / "models"

REPORT_DIR = ROOT / "data/processed/MAS/reports/phase4"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# LOAD TRAINING DATA
# ============================================================

print("=" * 65)
print("SVM HYPERPARAMETER TUNING")
print("=" * 65)

train_df = pd.read_csv(TRAIN_PATH)

metadata_columns = ["filename", "source_video", "target"]

X_train = train_df.drop(columns=metadata_columns)
y_train = train_df["target"].astype(str)
groups = train_df["source_video"].astype(str)


# ============================================================
# DATA VALIDATION
# ============================================================

print("\n--- DATA VALIDATION ---")

if X_train.shape[1] != 63:
    raise ValueError(
        f"Expected 63 features, found {X_train.shape[1]}"
    )

if not X_train.columns.is_unique:
    raise ValueError("Duplicate feature columns detected.")

if X_train.isna().any().any():
    raise ValueError("Missing values detected.")

if not np.isfinite(X_train.to_numpy()).all():
    raise ValueError("Infinite values detected.")

print("Feature validation passed!")
print("Training samples:", len(X_train))
print("Unique source videos:", groups.nunique())
print("Number of features:", X_train.shape[1])


# ============================================================
# SVM PIPELINE
# ============================================================

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC(
        kernel="rbf",
        random_state=42
    ))
])


# ============================================================
# PARAMETER GRID
# ============================================================

param_grid = {
    "svm__C": [0.1, 1, 10, 100],
    "svm__gamma": ["scale", "auto", 0.01],
    "svm__class_weight": [None, "balanced"]
}


# ============================================================
# GROUP-AWARE CROSS-VALIDATION
# ============================================================

cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# ============================================================
# GRID SEARCH
# ============================================================

grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    scoring="f1_macro",
    cv=cv,
    n_jobs=-1,
    verbose=1,
    return_train_score=True
)

print("\n--- STARTING GRID SEARCH ---")

grid_search.fit(
    X_train,
    y_train,
    groups=groups
)


# ============================================================
# RESULTS
# ============================================================

print("\n--- GRID SEARCH RESULTS ---")

print("Best parameters:", grid_search.best_params_)

print(
    "Best CV Macro F1:",
    round(grid_search.best_score_, 4)
)


# ============================================================
# SAVE TUNED MODEL
# ============================================================

model_path = MODEL_DIR / "mas_stress_svm_tuned.joblib"

joblib.dump(
    grid_search.best_estimator_,
    model_path
)


# ============================================================
# SAVE ALL GRID SEARCH RESULTS
# ============================================================

results = pd.DataFrame(grid_search.cv_results_)

results = results.sort_values(
    by="rank_test_score"
)

results_path = REPORT_DIR / "svm_grid_search_results.csv"

results.to_csv(
    results_path,
    index=False
)


# ============================================================
# FINAL OUTPUT
# ============================================================

print("\n--- SAVED FILES ---")
print("Tuned model:", model_path)
print("Grid search results:", results_path)

print("\nGrid search completed successfully!")
