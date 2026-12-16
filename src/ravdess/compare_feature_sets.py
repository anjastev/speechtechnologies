
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# --------------------------------------------------
# 1. PATHS AND SETTINGS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

COMMON_CSV = (
    ROOT / "data" / "processed" / "RAVDESS"
    / "common_features.csv"
)

EXTENDED_CSV = (
    ROOT / "data" / "processed" / "RAVDESS"
    / "extended_features.csv"
)

OUTPUT_DIR = ROOT / "data" / "processed" / "RAVDESS" / "feature_comparison"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TEST_SIZE = 0.20
RANDOM_STATE = 42

SVM_C = 3
SVM_GAMMA = "scale"


# --------------------------------------------------
# 2. LOAD DATASETS
# --------------------------------------------------

print("Loading RAVDESS feature datasets...")

common_df = pd.read_csv(COMMON_CSV)
extended_df = pd.read_csv(EXTENDED_CSV)

print(f"Common dataset shape: {common_df.shape}")
print(f"Extended dataset shape: {extended_df.shape}")


# --------------------------------------------------
# 3. CHECK DATA CONSISTENCY
# --------------------------------------------------

required_columns = ["filename", "emotion", "actor_id"]

for column in required_columns:
    if column not in common_df.columns:
        raise ValueError(
            f"Column '{column}' missing from common dataset."
        )

    if column not in extended_df.columns:
        raise ValueError(
            f"Column '{column}' missing from extended dataset."
        )

if common_df["filename"].duplicated().any():
    raise ValueError("Duplicate filenames in common dataset.")

if extended_df["filename"].duplicated().any():
    raise ValueError("Duplicate filenames in extended dataset.")

common_df = common_df.sort_values("filename").reset_index(drop=True)
extended_df = extended_df.sort_values("filename").reset_index(drop=True)

if common_df["filename"].tolist() != extended_df["filename"].tolist():
    raise ValueError(
        "The filenames do not match between datasets."
    )

if common_df["emotion"].tolist() != extended_df["emotion"].tolist():
    raise ValueError(
        "Emotion labels do not match between datasets."
    )

if common_df["actor_id"].tolist() != extended_df["actor_id"].tolist():
    raise ValueError(
        "Actor IDs do not match between datasets."
    )

print("Dataset consistency check passed.")


# --------------------------------------------------
# 4. SELECT FEATURE COLUMNS
# --------------------------------------------------

metadata_columns = {
    "filename",
    "audio_path",
    "emotion",
    "emotion_code",
    "intensity",
    "statement",
    "repetition",
    "actor_id",
    "gender"
}

common_feature_columns = [
    column
    for column in common_df.columns
    if column.endswith("_mean") or column.endswith("_std")
]

extended_feature_columns = [
    column
    for column in extended_df.select_dtypes(include=np.number).columns
    if column not in metadata_columns
]

if len(common_feature_columns) != 32:
    raise ValueError(
        f"Expected 32 common features, found "
        f"{len(common_feature_columns)}."
    )

if len(extended_feature_columns) != 105:
    raise ValueError(
        f"Expected 105 extended features, found "
        f"{len(extended_feature_columns)}."
    )

print(f"Common features: {len(common_feature_columns)}")
print(f"Extended features: {len(extended_feature_columns)}")


# --------------------------------------------------
# 5. PREPARE X AND Y
# --------------------------------------------------

X_common = common_df[common_feature_columns].copy()
X_extended = extended_df[extended_feature_columns].copy()

y = common_df["emotion"].copy()
groups = common_df["actor_id"].copy()

if X_common.isna().sum().sum() > 0:
    raise ValueError("Missing values found in common features.")

if X_extended.isna().sum().sum() > 0:
    raise ValueError("Missing values found in extended features.")

labels = sorted(y.unique())

print(f"Emotion classes: {labels}")


# --------------------------------------------------
# 6. CREATE ACTOR-INDEPENDENT SPLIT
# --------------------------------------------------

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE
)

train_idx, test_idx = next(
    splitter.split(X_common, y, groups)
)

X_common_train = X_common.iloc[train_idx]
X_common_test = X_common.iloc[test_idx]

X_extended_train = X_extended.iloc[train_idx]
X_extended_test = X_extended.iloc[test_idx]

y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

train_actors = set(groups.iloc[train_idx])
test_actors = set(groups.iloc[test_idx])

if train_actors.intersection(test_actors):
    raise ValueError("Actor leakage detected!")

print("\nActor-independent split:")
print(f"Training recordings: {len(train_idx)}")
print(f"Testing recordings: {len(test_idx)}")
print(f"Training actors: {len(train_actors)}")
print(f"Testing actors: {len(test_actors)}")


# --------------------------------------------------
# 7. DEFINE SVM MODEL
# --------------------------------------------------

def create_svm_model():

    return Pipeline([
        ("scaler", StandardScaler()),
        (
            "svc",
            SVC(
                kernel="rbf",
                C=SVM_C,
                gamma=SVM_GAMMA,
                class_weight="balanced"
            )
        )
    ])


# --------------------------------------------------
# 8. TRAIN AND EVALUATE BOTH MODELS
# --------------------------------------------------

def evaluate_model(name, X_train, X_test):

    print("\n" + "=" * 60)
    print(f"TRAINING: {name}")
    print("=" * 60)

    model = create_svm_model()

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    macro_precision = precision_score(
        y_test,
        predictions,
        labels=labels,
        average="macro",
        zero_division=0
    )

    macro_recall = recall_score(
        y_test,
        predictions,
        labels=labels,
        average="macro",
        zero_division=0
    )

    macro_f1 = f1_score(
        y_test,
        predictions,
        labels=labels,
        average="macro",
        zero_division=0
    )

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro Precision: {macro_precision:.4f}")
    print(f"Macro Recall: {macro_recall:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=labels,
            zero_division=0
        )
    )

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=labels
    )

    report = classification_report(
        y_test,
        predictions,
        labels=labels,
        output_dict=True,
        zero_division=0
    )

    pd.DataFrame(
        cm,
        index=labels,
        columns=labels
    ).to_csv(
        OUTPUT_DIR / f"{name}_confusion_matrix.csv"
    )

    pd.DataFrame(report).transpose().to_csv(
        OUTPUT_DIR / f"{name}_classification_report.csv"
    )

    joblib.dump(
        {
            "model": model,
            "feature_columns": list(X_train.columns),
            "labels": labels,
            "dataset": "RAVDESS",
            "feature_set": name,
            "C": SVM_C,
            "gamma": SVM_GAMMA
        },
        OUTPUT_DIR / f"{name}_model.joblib"
    )

    return {
        "model": name,
        "features": X_train.shape[1],
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1
    }


# --------------------------------------------------
# 9. RUN COMPARISON
# --------------------------------------------------

common_results = evaluate_model(
    "common_32",
    X_common_train,
    X_common_test
)

extended_results = evaluate_model(
    "extended_105",
    X_extended_train,
    X_extended_test
)


# --------------------------------------------------
# 10. SAVE COMPARISON RESULTS
# --------------------------------------------------

results_df = pd.DataFrame([
    common_results,
    extended_results
])

results_df.to_csv(
    OUTPUT_DIR / "feature_comparison_results.csv",
    index=False
)

print("\n" + "=" * 60)
print("FEATURE SET COMPARISON")
print("=" * 60)

print(results_df.to_string(index=False))

accuracy_difference = (
    extended_results["accuracy"]
    - common_results["accuracy"]
)

f1_difference = (
    extended_results["macro_f1"]
    - common_results["macro_f1"]
)

print("\nDifference (Extended - Common):")
print(f"Accuracy difference: {accuracy_difference:+.4f}")
print(f"Macro F1 difference: {f1_difference:+.4f}")

if f1_difference > 0:
    print("\nExtended features improved Macro F1.")
elif f1_difference < 0:
    print("\nCommon features achieved better Macro F1.")
else:
    print("\nBoth feature sets achieved the same Macro F1.")

print("\nResults saved to:")
print(OUTPUT_DIR)

print("\nComparison completed successfully!")
