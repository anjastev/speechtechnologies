
from pathlib import Path

import pandas as pd

from sklearn.model_selection import (
    GroupShuffleSplit,
    StratifiedGroupKFold,
    GridSearchCV
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

PROJECT_ROOT = Path(__file__).resolve().parents[2]

FEATURES_FILE = (
    PROJECT_ROOT / "data" / "processed" / "CREMA-D"
    / "cremad_features.csv"
)


def evaluate_models():
    df = pd.read_csv(FEATURES_FILE)

    X = df.drop(
        columns=["filename", "actor_id", "emotion", "intensity"]
    )
    y = df["emotion"]
    groups = df["actor_id"]

    # Recreate the original independent actor split.
    # The test actors will NOT be used during optimization.
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=42
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups)
    )

    X_train = X.iloc[train_idx]
    y_train = y.iloc[train_idx]
    groups_train = groups.iloc[train_idx]

    test_actors = set(groups.iloc[test_idx])
    train_actors = set(groups_train)

    print("CREMA-D MODEL OPTIMIZATION")
    print("==========================")
    print("Training recordings:", len(X_train))
    print("Training actors:", len(train_actors))
    print("Reserved test actors:", len(test_actors))

    # Verify that the actor groups are separate.
    assert train_actors.isdisjoint(test_actors)

    # Five-fold cross-validation grouped by actor.
    cv = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(
            kernel="rbf"
        ))
    ])

    # Include the current model's parameters in the search.
    param_grid = {
        "svm__C": [0.1, 1, 3, 10, 30, 100],
        "svm__gamma": [
            "scale",
            "auto",
            0.001,
            0.01,
            0.1
        ]
    }

    search = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        scoring="f1_macro",
        cv=cv,
        n_jobs=-1,
        verbose=2,
        refit=True,
        return_train_score=True
    )

    print("\nStarting 5-fold Group Cross-Validation...")
    print("Optimization metric: Macro F1")
    print("The reserved test actors are not used.")

    search.fit(
        X_train,
        y_train,
        groups=groups_train
    )

    results = pd.DataFrame(search.cv_results_)

    results = results.sort_values(
        by="rank_test_score"
    )

    print("\nTOP 10 PARAMETER COMBINATIONS")
    print("=============================")

    columns = [
        "param_svm__C",
        "param_svm__gamma",
        "mean_test_score",
        "std_test_score",
        "mean_train_score",
        "rank_test_score"
    ]

    print(
        results[columns]
        .head(10)
        .to_string(index=False)
    )

    print("\nBEST PARAMETERS")
    print("===============")
    print(search.best_params_)

    print(
        f"Best Macro F1: "
        f"{search.best_score_:.4f}"
    )

    # Save CV results for later comparison.
    output_file = (
        PROJECT_ROOT / "data" / "processed" / "CREMA-D"
        / "cremad_optimization_results.csv"
    )

    results.to_csv(output_file, index=False)

    print("\nResults saved to:")
    print(output_file)

    print("\nOptimization completed.")
    print("No final test data was used.")
    print("No existing model was overwritten.")


if __name__ == "__main__":
    evaluate_models()
