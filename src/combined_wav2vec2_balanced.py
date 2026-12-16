import json

import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

from experiment_utils import (
    load_combined,
    dataset_sample_weights,
    make_output_dir,
)


def main():
    X, metadata = load_combined()

    y = (
        metadata["emotion"]
        .astype(str)
        .str.lower()
        .to_numpy()
    )

    groups = metadata["actor_id"].to_numpy()

    dataset_weights = dataset_sample_weights(metadata)

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=42,
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups)
    )

    train_actors = set(groups[train_idx])
    test_actors = set(groups[test_idx])

    if train_actors.intersection(test_actors):
        raise RuntimeError(
            "Истите актери се појавуваат во train и test!"
        )

    experiments = [
        ("original", False),
        ("dataset_balanced", True),
    ]

    results = []

    output_dir = make_output_dir("dataset_balance")

    for experiment_name, use_weights in experiments:

        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=1.0,
                max_iter=3000,
                class_weight="balanced",
                random_state=42,
            ),
        )

        fit_arguments = {}

        if use_weights:
            fit_arguments[
                "logisticregression__sample_weight"
            ] = dataset_weights[train_idx]

        model.fit(
            X[train_idx],
            y[train_idx],
            **fit_arguments,
        )

        predictions = model.predict(X[test_idx])

        metrics = {
            "experiment": experiment_name,
            "accuracy": accuracy_score(
                y[test_idx],
                predictions
            ),
            "macro_precision": precision_score(
                y[test_idx],
                predictions,
                average="macro",
                zero_division=0,
            ),
            "macro_recall": recall_score(
                y[test_idx],
                predictions,
                average="macro",
                zero_division=0,
            ),
            "macro_f1": f1_score(
                y[test_idx],
                predictions,
                average="macro",
                zero_division=0,
            ),
        }

        results.append(metrics)

        labels = sorted(np.unique(y))

        report = classification_report(
            y[test_idx],
            predictions,
            labels=labels,
            zero_division=0,
        )

        (output_dir / f"{experiment_name}_report.txt").write_text(
            report,
            encoding="utf-8",
        )

        matrix = confusion_matrix(
            y[test_idx],
            predictions,
            labels=labels,
        )

        pd.DataFrame(
            matrix,
            index=labels,
            columns=labels,
        ).to_csv(
            output_dir / f"{experiment_name}_confusion_matrix.csv"
        )

        prediction_data = pd.DataFrame({
            "filename": metadata.iloc[test_idx]["filename"].to_numpy(),
            "dataset": metadata.iloc[test_idx]["dataset"].to_numpy(),
            "true_emotion": y[test_idx],
            "predicted_emotion": predictions,
        })

        prediction_data.to_csv(
            output_dir / f"{experiment_name}_predictions.csv",
            index=False,
        )

        joblib.dump(
            model,
            output_dir / f"{experiment_name}_model.joblib",
        )

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        output_dir / "comparison.csv",
        index=False,
    )

    split_info = {
        "total_samples": len(metadata),
        "train_samples": len(train_idx),
        "test_samples": len(test_idx),
        "train_actors": len(train_actors),
        "test_actors": len(test_actors),
        "train_dataset_counts": (
            metadata.iloc[train_idx]["dataset"]
            .value_counts()
            .to_dict()
        ),
        "test_dataset_counts": (
            metadata.iloc[test_idx]["dataset"]
            .value_counts()
            .to_dict()
        ),
    }

    with open(
        output_dir / "split_info.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            split_info,
            file,
            indent=4,
        )

    print("\nРЕЗУЛТАТИ:")
    print(results_df.to_string(index=False))

    print("\nПодатоците се зачувани во:")
    print(output_dir)


if __name__ == "__main__":
    main()