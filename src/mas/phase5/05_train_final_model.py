
import json
import joblib
import pandas as pd

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_PATH = (
    PROJECT_ROOT / "data" / "processed" / "MAS"
    / "splits" / "train.csv"
)

MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = (
    PROJECT_ROOT / "data" / "processed" / "MAS"
    / "reports" / "phase5"
)

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "mas_stress_logreg_final.joblib"
METADATA_PATH = REPORT_DIR / "final_model_metadata.json"


print("=" * 65)
print("PHASE 5.5 - FINAL MODEL TRAINING")
print("=" * 65)


# --------------------------------------------------
# 1. LOAD TRAINING DATA
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)

excluded_columns = [
    "filename",
    "source_video",
    "target"
]

feature_columns = [
    col for col in df.columns
    if col not in excluded_columns
]

X_train = df[feature_columns]
y_train = df["target"]

print("\n--- DATA VALIDATION ---")
print(f"Training samples: {len(df)}")
print(f"Source videos: {df['source_video'].nunique()}")
print(f"Features: {len(feature_columns)}")

assert len(df) == 306
assert len(feature_columns) == 63
assert not X_train.isnull().any().any()


# --------------------------------------------------
# 2. DEFINE FINAL MODEL
# --------------------------------------------------

final_model = Pipeline([
    ("scaler", StandardScaler()),
    (
        "classifier",
        LogisticRegression(
            C=1,
            class_weight=None,
            max_iter=3000,
            random_state=42
        )
    )
])


# --------------------------------------------------
# 3. TRAIN FINAL MODEL
# --------------------------------------------------

print("\nTraining final Logistic Regression model...")

final_model.fit(X_train, y_train)

print("Training completed!")


# --------------------------------------------------
# 4. SAVE MODEL
# --------------------------------------------------

joblib.dump(final_model, MODEL_PATH)

metadata = {
    "model_name": "Logistic Regression",
    "dataset": "MAS",
    "training_samples": int(len(df)),
    "source_videos": int(df["source_video"].nunique()),
    "number_of_features": len(feature_columns),
    "feature_columns": feature_columns,
    "parameters": {
        "C": 1,
        "class_weight": None,
        "max_iter": 3000,
        "random_state": 42
    },
    "scaling": "StandardScaler",
    "target_classes": sorted(y_train.unique().tolist()),
    "training_split": "train.csv",
    "test_set_used_for_training": False
}

with open(METADATA_PATH, "w", encoding="utf-8") as file:
    json.dump(metadata, file, indent=4, ensure_ascii=False)


print("\n--- FINAL MODEL INFORMATION ---")
print(f"Model: {MODEL_PATH}")
print(f"Metadata: {METADATA_PATH}")
print(f"Classes: {metadata['target_classes']}")
print(f"Features: {len(feature_columns)}")

print("\nFinal model saved successfully!")
