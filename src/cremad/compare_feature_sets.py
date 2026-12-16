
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
    confusion_matrix,
)


# --------------------------------------------------
# PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "processed" / "CREMA-D"
OUTPUT_DIR = DATA_DIR / "feature_comparison"

COMMON_FILE = DATA_DIR / "common_features.csv"
EXTENDED_FILE = DATA_DIR / "extended_features.csv"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

common_df = pd.read_csv(COMMON_FILE)
extended_df = pd.read_csv(EXTENDED_FILE)

print("Common dataset shape:", common_df.shape)
print("Extended dataset shape:", extended_df.shape)


# --------------------------------------------------
# METADATA VALIDATION
# --------------------------------------------------

metadata_columns = {
    "filename",
    "file_path",
    "emotion",
    "emotion_code",
    "intensity",
    "actor_id",
    "sentence",
}

required_columns = {"filename", "emotion", "actor_id"}

for column in required_columns:
    if column not in common_df.columns:
        raise ValueError(f"Missing column in common dataset: {column}")

    if column not in extended_df.columns:
        raise ValueError(f"Missing column in extended dataset: {column}")


common_df = common_df.sort_values("filename").reset_index(drop=True)
extended_df = extended_df.sort_values("filename").reset_index(drop=True)

if len(common_df) != len(extended_df):
    raise ValueError("The datasets have different numbers of recordings.")

if not common_df["filename"].equals(extended_df["filename"]):
    raise ValueError("Recording filenames do not match.")

if not common_df["emotion"].equals(extended_df["emotion"]):
    raise ValueError("Emotion labels do not match.")

if not common_df["actor_id"].equals(extended_df["actor_id"]):
    raise ValueError("Actor IDs do not match.")

print("\nMetadata validation passed.")


# --------------------------------------------------
# SELECT FEATURES
# --------------------------------------------------

common_features = [
    column
    for column in common_df.select_dtypes(include=np.number).columns
    if column not in metadata_columns
]

extended_features = [
    column
    for column in extended_df.select_dtypes(include=np.number).columns
    if column not in metadata_columns
]

X_common = common_df[common_features].copy()
X_extended = extended_df[extended_features].copy()

y = common_df["emotion"]
groups = common_df["actor_id"]

print("\nNumber of common features:", len(common_features))
print("Number of extended features:", len(extended_features))

if len(common_features) != 32:
    raise ValueError(
        f"Expected 32 common features, found {len(common_features)}"
    )

if len(extended_features) != 105:
    raise ValueError(
        f"Expected 105 extended features, found {len(extended_features)}"
    )

if X_common.isnull().any().any() or X_extended.isnull().any().any():
    raise ValueError("Missing values detected in feature datasets.")


# --------------------------------------------------
# SAME ACTOR-BASED TRAIN / TEST SPLIT
# --------------------------------------------------

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X_common, y, groups=groups)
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
    raise ValueError("Actor leakage detected between train and test sets.")

print("\nTrain recordings:", len(train_idx))
print("Test recordings:", len(test_idx))
print("Train actors:", len(train_actors))
print("Test actors:", len(test_actors))


# --------------------------------------------------
# MODEL
# --------------------------------------------------

def create_model():
    return Pipeline([
        ("scaler", StandardScaler()),
        (
            "svc",
            SVC(
                kernel="rbf",
                C=3,
                gamma="scale",
                class_weight="balanced"
            )
        )
    ])


# --------------------------------------------------
# EVALUATION
# --------------------------------------------------

def evaluate_model(name, X_train, X_test):

    model = create_model()

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    print(f"\n{'=' * 50}")
    print(name)
    print(f"{'=' * 50}")

    print(f"Accuracy:        {accuracy:.4f}")
    print(f"Macro Precision: {precision:.4f}")
    print(f"Macro Recall:    {recall:.4f}")
    print(f"Macro F1:        {macro_f1:.4f}")

    print("\nClassification report:")
    report = classification_report(
        y_test,
        predictions,
        zero_division=0
    )
    print(report)

    labels = sorted(y.unique())

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=labels
    )

    pd.DataFrame(
        cm,
        index=labels,
        columns=labels
    ).to_csv(
        OUTPUT_DIR / f"{name}_confusion_matrix.csv"
    )

    report_df = pd.DataFrame(
        classification_report(
            y_test,
            predictions,
            output_dict=True,
            zero_division=0
        )
    ).transpose()

    report_df.to_csv(
        OUTPUT_DIR / f"{name}_classification_report.csv"
    )

    joblib.dump(
        model,
        OUTPUT_DIR / f"{name}_model.joblib"
    )

    return {
        "feature_set": name,
        "number_of_features": X_train.shape[1],
        "accuracy": accuracy,
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1": macro_f1
    }


# --------------------------------------------------
# RUN BOTH EXPERIMENTS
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
# COMPARISON
# --------------------------------------------------

results_df = pd.DataFrame([
    common_results,
    extended_results
])

results_df.to_csv(
    OUTPUT_DIR / "feature_comparison_results.csv",
    index=False
)

print("\n" + "=" * 50)
print("FEATURE SET COMPARISON")
print("=" * 50)

print(results_df.to_string(index=False))

print("\nDifferences (Extended - Common):")

for metric in [
    "accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1"
]:
    difference = (
        extended_results[metric] - common_results[metric]
    )
    print(f"{metric}: {difference:+.4f}")

print("\nResults saved in:")
print(OUTPUT_DIR)
