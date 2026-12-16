
import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parents[3]

TRAIN_PATH = ROOT / "data/processed/MAS/splits/train.csv"


df = pd.read_csv(TRAIN_PATH)

metadata_columns = ["filename", "source_video", "target"]

X = df.drop(columns=metadata_columns)
y = df["target"].astype(str)
groups = df["source_video"].astype(str)

# Validate feature columns
if X.shape[1] != 63:
    raise ValueError(
        f"Expected 63 features, found {X.shape[1]}"
    )

if not X.columns.is_unique:
    raise ValueError("Duplicate feature columns detected.")

if X.isna().any().any():
    raise ValueError("Missing values detected.")

if not np.isfinite(X.to_numpy()).all():
    raise ValueError("Infinite values detected.")

print("\n--- FEATURE VALIDATION ---")
print("Feature validation passed!")
print("Number of features:", X.shape[1])
print("MFCC:", sum(c.startswith("mfcc_") for c in X.columns))
print("Spectral:", sum(c.startswith(
    ("zcr_", "rms_", "centroid_", "bandwidth_", "rolloff_")
) for c in X.columns))
print("F0:", sum(c.startswith(("f0_", "voiced_ratio")) for c in X.columns))
print("Chroma:", sum(c.startswith("chroma_") for c in X.columns))


models = {
    "Dummy": DummyClassifier(strategy="most_frequent"),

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
    ]),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    )
}

cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scoring = {
    "accuracy": "accuracy",
    "f1_macro": "f1_macro",
    "precision_macro": "precision_macro",
    "recall_macro": "recall_macro"
}

results = []

print("=" * 65)
print("GROUP-AWARE MODEL COMPARISON")
print("=" * 65)

for name, model in models.items():

    scores = cross_validate(
        model,
        X,
        y,
        groups=groups,
        cv=cv,
        scoring=scoring,
        n_jobs=-1
    )

    result = {
        "model": name,
        "accuracy_mean": scores["test_accuracy"].mean(),
        "accuracy_std": scores["test_accuracy"].std(),
        "f1_macro_mean": scores["test_f1_macro"].mean(),
        "f1_macro_std": scores["test_f1_macro"].std(),
        "precision_macro_mean": scores["test_precision_macro"].mean(),
        "recall_macro_mean": scores["test_recall_macro"].mean()
    }

    results.append(result)

    print(f"\n{name}")
    print(f"Accuracy: {result['accuracy_mean']:.4f} "
          f"+/- {result['accuracy_std']:.4f}")
    print(f"Macro F1: {result['f1_macro_mean']:.4f} "
          f"+/- {result['f1_macro_std']:.4f}")
    print(f"Precision: {result['precision_macro_mean']:.4f}")
    print(f"Recall: {result['recall_macro_mean']:.4f}")

results_df = pd.DataFrame(results).sort_values(
    "f1_macro_mean",
    ascending=False
)

OUTPUT_DIR = ROOT / "data/processed/MAS/reports/phase4"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

results_df.to_csv(
    OUTPUT_DIR / "model_comparison.csv",
    index=False
)

print("\n" + "=" * 65)
print("FINAL MODEL RANKING (MACRO F1)")
print("=" * 65)

print(results_df.to_string(index=False))

print("\nResults saved to:")
print(OUTPUT_DIR / "model_comparison.csv")
