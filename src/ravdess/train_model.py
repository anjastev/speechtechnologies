
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from config import (
    FEATURES_PATH,
    MODEL_PATH,
    PROCESSED_DIR
)


NON_FEATURE_COLUMNS = [
    "filename",
    "emotion",
    "actor_id",
    "gender",
    "audio_path"
]


def main():

    df = pd.read_csv(FEATURES_PATH)

    df = df.dropna()

    feature_columns = [
        col for col in df.columns
        if col not in NON_FEATURE_COLUMNS
    ]

    X = df[feature_columns]

    y = df["emotion"]

    groups = df["actor_id"]

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=42
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups=groups)
    )

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    model = Pipeline([
        ("scaler", StandardScaler()),

        ("classifier", SVC(
            kernel="rbf",
            C=3,
            gamma="scale",
            class_weight="balanced",
            probability=True,
            random_state=42
        ))
    ])

    print("Training model...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    print("\nTest actors:")
    print(sorted(groups.iloc[test_idx].unique()))

    print("\nAccuracy:")
    print(accuracy_score(y_test, predictions))

    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )

    labels = sorted(y.unique())

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=labels
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=labels
    )

    display.plot(xticks_rotation=45)

    plt.tight_layout()

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    plt.savefig(
        PROCESSED_DIR / "confusion_matrix.png",
        dpi=150
    )

    plt.show()

    joblib.dump(
        {
            "model": model,
            "feature_columns": feature_columns,
            "labels": labels
        },
        MODEL_PATH
    )

    print("\nModel saved:", MODEL_PATH)


if __name__ == "__main__":
    main()
