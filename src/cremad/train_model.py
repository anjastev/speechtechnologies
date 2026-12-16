
from pathlib import Path

import joblib
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

FEATURES_FILE = (
    PROJECT_ROOT / "data" / "processed" / "CREMA-D"
    / "cremad_features.csv"
)

MODEL_FILE = (
    PROJECT_ROOT / "data" / "processed" / "CREMA-D"
    / "cremad_emotion_model.joblib"
)


def train_model():
    df = pd.read_csv(FEATURES_FILE)

    # Input features
    X = df.drop(
        columns=["filename", "actor_id", "emotion", "intensity"]
    )

    # Target labels
    y = df["emotion"]

    # Actors used for independent train/test split
    groups = df["actor_id"]

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=42
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups)
    )

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    train_actors = set(groups.iloc[train_idx])
    test_actors = set(groups.iloc[test_idx])

    print("CREMA-D MODEL TRAINING")
    print("----------------------")
    print("Training recordings:", len(X_train))
    print("Testing recordings:", len(X_test))
    print("Training actors:", len(train_actors))
    print("Testing actors:", len(test_actors))
    print("Test actor IDs:", sorted(test_actors))

    # SVM pipeline with feature scaling
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(
            kernel="rbf",
            C=10,
            gamma="scale"
        ))
    ])

    print("\nTraining SVM model...")
    model.fit(X_train, y_train)

    # Predictions
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    print("\nMODEL EVALUATION")
    print("----------------")
    print(f"Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    print("\nConfusion Matrix:")
    print(confusion_matrix(
        y_test,
        y_pred,
        labels=sorted(y.unique())
    ))

    # Save model
    joblib.dump(model, MODEL_FILE)

    print("\nModel saved to:")
    print(MODEL_FILE)


if __name__ == "__main__":
    train_model()
