
from pathlib import Path
import joblib
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, classification_report

ROOT = Path(__file__).resolve().parents[1]

DATASETS = {
    "RAVDESS": ROOT / "data/processed/RAVDESS/common_features.csv",
    "CREMA-D": ROOT / "data/processed/CREMA-D/common_features.csv",
}

FEATURE_PREFIXES = ("mfcc_", "chroma_", "rms_", "zcr_")


def train_dataset(name, csv_path):
    df = pd.read_csv(csv_path)

    feature_columns = [
        col for col in df.columns
        if col.startswith(FEATURE_PREFIXES)
    ]

    X = df[feature_columns]
    y = df["emotion"].astype(str)
    groups = df["actor_id"]

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=42
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups=groups)
    )

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(
            kernel="rbf",
            C=3,
            gamma="scale",
            class_weight="balanced"
        ))
    ])

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print(f"\n===== {name} =====")
    print("Train recordings:", len(train_idx))
    print("Test recordings:", len(test_idx))
    print("Train actors:", groups.iloc[train_idx].nunique())
    print("Test actors:", groups.iloc[test_idx].nunique())
    print("Accuracy:", round(accuracy_score(y_test, predictions), 4))
    print("Macro F1:", round(
        f1_score(y_test, predictions, average="macro"), 4
    ))
    print("\nClassification report:")
    print(classification_report(y_test, predictions, zero_division=0))

    output_dir = ROOT / "models"
    output_dir.mkdir(exist_ok=True)

    model_path = output_dir / f"{name.lower().replace('-', '')}_common_svm.joblib"

    joblib.dump({
        "model": model,
        "feature_columns": feature_columns,
        "labels": sorted(y.unique()),
        "dataset": name,
    }, model_path)

    print("Saved model:", model_path)


if __name__ == "__main__":
    for name, path in DATASETS.items():
        train_dataset(name, path)
