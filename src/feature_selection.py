
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import (
    GroupShuffleSplit,
    StratifiedGroupKFold,
    GridSearchCV
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)


ROOT = Path(__file__).resolve().parents[1]

DATASETS = {
    "RAVDESS": {
        "folder": "RAVDESS",
        "C": 3,
        "gamma": 0.01
    },
    "CREMA-D": {
        "folder": "CREMA-D",
        "C": 3,
        "gamma": "scale"
    }
}

METADATA = {
    "filename", "file_path", "audio_path",
    "emotion", "emotion_code", "intensity",
    "actor_id", "sentence", "statement",
    "repetition", "gender"
}


def run_experiment(name, settings):

    data_dir = ROOT / "data" / "processed" / settings["folder"]
    df = pd.read_csv(data_dir / "extended_features.csv")

    feature_cols = [
        c for c in df.select_dtypes(include=np.number).columns
        if c not in METADATA
    ]

    X = df[feature_cols]
    y = df["emotion"]
    groups = df["actor_id"]

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=42
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups)
    )

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    train_groups = groups.iloc[train_idx]

    pipeline = Pipeline([
        ("selector", SelectKBest(score_func=f_classif)),
        ("scaler", StandardScaler()),
        ("svm", SVC(
            kernel="rbf",
            C=settings["C"],
            gamma=settings["gamma"],
            class_weight="balanced"
        ))
    ])

    param_grid = {
        "selector__k": [20, 40, 60, 80, "all"]
    }

    cv = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    search = GridSearchCV(
        pipeline,
        param_grid,
        scoring="f1_macro",
        cv=cv,
        n_jobs=-1,
        verbose=1
    )

    search.fit(X_train, y_train, groups=train_groups)

    predictions = search.predict(X_test)

    print("\n", "=" * 50)
    print(name)
    print("=" * 50)
    print("Best parameters:", search.best_params_)
    print("Best CV Macro F1:", round(search.best_score_, 4))
    print("Test Accuracy:", round(accuracy_score(y_test, predictions), 4))
    print("Test Macro F1:", round(f1_score(
        y_test, predictions, average="macro"
    ), 4))

    print("\nClassification report:")
    print(classification_report(y_test, predictions, zero_division=0))

    output = data_dir / "feature_selection"
    output.mkdir(exist_ok=True)

    joblib.dump(search.best_estimator_, output / "best_model.joblib")

    selected_mask = search.best_estimator_["selector"].get_support()
    selected_features = np.array(feature_cols)[selected_mask]

    pd.DataFrame({
        "feature": selected_features
    }).to_csv(output / "selected_features.csv", index=False)

    results = pd.DataFrame(search.cv_results_)
    results.to_csv(output / "feature_selection_cv_results.csv", index=False)

    print("Saved results to:", output)


for dataset, settings in DATASETS.items():
    run_experiment(dataset, settings)
