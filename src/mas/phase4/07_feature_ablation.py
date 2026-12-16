
import pandas as pd

from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedGroupKFold, cross_validate


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

TRAIN_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "MAS"
    / "splits"
    / "train.csv"
)

REPORT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "MAS"
    / "reports"
    / "phase4"
)

REPORT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = REPORT_DIR / "feature_ablation_results.csv"


# ============================================================
# LOAD DATA
# ============================================================

print("\n--- FEATURE ABLATION ANALYSIS ---")

train_metadata = pd.read_csv(TRAIN_PATH)

metadata_columns = ["filename", "source_video", "target"]

# train.csv already contains the extracted audio features.
# Do NOT merge it again with mas_audio_features.csv.

all_features = [
    column
    for column in train_metadata.columns
    if column not in metadata_columns
]

X = train_metadata[all_features]
y = train_metadata["target"].astype(str)
groups = train_metadata["source_video"].astype(str)

print("Training samples:", len(train_metadata))
print("Unique source videos:", groups.nunique())
print("Total extracted features:", len(all_features))


# ============================================================
# FEATURE GROUPS
# ============================================================

mfcc_features = [
    column for column in all_features
    if column.startswith("mfcc_")
]

spectral_features = [
    column for column in all_features
    if column.startswith((
        "zcr_",
        "rms_",
        "centroid_",
        "bandwidth_",
        "rolloff_"
    ))
]

f0_features = [
    column for column in all_features
    if column.startswith(("f0_", "voiced_ratio"))
]

chroma_features = [
    column for column in all_features
    if column.startswith("chroma_")
]


# ============================================================
# FEATURE VALIDATION
# ============================================================

print("\n--- FEATURE COLUMN CHECK ---")

print("Total feature columns:", len(all_features))
print("MFCC:", len(mfcc_features))
print("Spectral:", len(spectral_features))
print("F0:", len(f0_features))
print("Chroma:", len(chroma_features))

expected_counts = {
    "MFCC": 26,
    "Spectral": 10,
    "F0": 3,
    "Chroma": 24
}

actual_counts = {
    "MFCC": len(mfcc_features),
    "Spectral": len(spectral_features),
    "F0": len(f0_features),
    "Chroma": len(chroma_features)
}

if actual_counts != expected_counts:
    raise ValueError(
        f"Feature group counts are incorrect!\n"
        f"Expected: {expected_counts}\n"
        f"Actual: {actual_counts}"
    )

if len(all_features) != 63:
    raise ValueError(
        f"Expected 63 features, but found {len(all_features)}."
    )

if len(set(all_features)) != len(all_features):
    raise ValueError("Duplicate feature column names detected.")

if X.isna().any().any():
    raise ValueError("Missing values detected in feature data.")

if X.isin([float("inf"), float("-inf")]).any().any():
    raise ValueError("Infinite values detected in feature data.")

print("\nFeature validation passed!")


# ============================================================
# FEATURE SETS
# ============================================================

feature_sets = {
    "MFCC + Spectral":
        mfcc_features + spectral_features,

    "MFCC + Spectral + F0":
        mfcc_features + spectral_features + f0_features,

    "All 63 Features":
        all_features
}


# ============================================================
# MODEL AND CROSS-VALIDATION
# ============================================================

model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", SVC(
        kernel="rbf",
        C=1,
        gamma="scale"
    ))
])

cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scoring = {
    "accuracy": "accuracy",
    "macro_f1": "f1_macro"
}


# ============================================================
# RUN FEATURE ABLATION
# ============================================================

results = []

for feature_set_name, selected_features in feature_sets.items():

    print(f"\n{feature_set_name}")
    print("-" * 50)

    X_selected = X[selected_features]

    print("Number of features:", len(selected_features))

    scores = cross_validate(
        model,
        X_selected,
        y,
        groups=groups,
        cv=cv,
        scoring=scoring,
        return_train_score=False,
        n_jobs=-1
    )

    accuracy_mean = scores["test_accuracy"].mean()
    accuracy_std = scores["test_accuracy"].std()

    macro_f1_mean = scores["test_macro_f1"].mean()
    macro_f1_std = scores["test_macro_f1"].std()

    print(
        f"Accuracy: {accuracy_mean:.4f} "
        f"+/- {accuracy_std:.4f}"
    )

    print(
        f"Macro F1: {macro_f1_mean:.4f} "
        f"+/- {macro_f1_std:.4f}"
    )

    results.append({
        "feature_set": feature_set_name,
        "number_of_features": len(selected_features),
        "accuracy_mean": accuracy_mean,
        "accuracy_std": accuracy_std,
        "macro_f1_mean": macro_f1_mean,
        "macro_f1_std": macro_f1_std
    })


# ============================================================
# SAVE AND DISPLAY RESULTS
# ============================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="macro_f1_mean",
    ascending=False
)

results_df.to_csv(OUTPUT_PATH, index=False)

print("\n--- FINAL COMPARISON ---")
print(results_df.to_string(index=False))

print("\nResults saved to:")
print(OUTPUT_PATH)
