
import pandas as pd

from pathlib import Path

from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parents[3]

TRAIN_PATH = ROOT / "data/processed/MAS/splits/train.csv"


import numpy as np

df = pd.read_csv(TRAIN_PATH)

metadata_columns = ["filename", "source_video", "target"]

X = df.drop(columns=metadata_columns)
y = df["target"].astype(str)
groups = df["source_video"].astype(str)

# Validate features
if X.shape[1] != 63:
    raise ValueError(f"Expected 63 features, found {X.shape[1]}")

if not X.columns.is_unique:
    raise ValueError("Duplicate feature columns detected.")

if X.isna().any().any():
    raise ValueError("Missing values detected.")

if not np.isfinite(X.to_numpy()).all():
    raise ValueError("Infinite values detected.")

print("\n--- FEATURE VALIDATION ---")
print("Feature validation passed!")
print("Number of features:", X.shape[1])
print("Training samples:", len(X))
print("Unique source videos:", groups.nunique())


cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=2000,
            random_state=42
        ))
    ]),

    "SVM": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", SVC(
            kernel="rbf",
            C=1.0,
            random_state=42
        ))
    ])
}

OUTPUT_DIR = ROOT / "data/processed/MAS/reports/phase4"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

for name, model in models.items():

    predictions = cross_val_predict(
        model,
        X,
        y,
        groups=groups,
        cv=cv,
        method="predict",
        n_jobs=-1
    )

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    print("\nCLASSIFICATION REPORT")
    report = classification_report(
        y,
        predictions,
        labels=["no_stress", "stress"],
        zero_division=0
    )
    print(report)

    print("CONFUSION MATRIX")
    matrix = confusion_matrix(
        y,
        predictions,
        labels=["no_stress", "stress"]
    )

    print("Rows = Actual, Columns = Predicted")
    print(matrix)

    report_path = OUTPUT_DIR / (
        name.lower().replace(" ", "_") + "_detailed.txt"
    )

    with open(report_path, "w", encoding="utf-8") as file:
        file.write(name + "\n\n")
        file.write(report)
        file.write("\nConfusion Matrix:\n")
        file.write(str(matrix))

    print(f"\nReport saved: {report_path}")
