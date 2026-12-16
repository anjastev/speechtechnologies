import warnings
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier

from sklearn.metrics import (
    f1_score,
    accuracy_score,
)

from experiment_utils import (
    load_combined,
    dataset_sample_weights,
    make_output_dir,
)


def get_models():
    models = {
        "Logistic_Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=1.0,
                max_iter=3000,
                class_weight="balanced",
                random_state=42,
            ),
        ),

        "SVM_RBF": make_pipeline(
            StandardScaler(),
            SVC(
                C=1.0,
                gamma="scale",
                class_weight="balanced",
            ),
        ),

        "Random_Forest": RandomForestClassifier(
            n_estimators=400,
            max_features="sqrt",
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        ),

        "MLP": make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(256, 128),
                alpha=0.001,
                learning_rate_init=0.001,
                max_iter=250,
                early_stopping=True,
                random_state=42,
            ),
        ),
    }

    try:
        from xgboost import XGBClassifier

        models["XGBoost"] = XGBClassifier(
            n_estimators=400,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            objective="multi:softprob",
            eval_metric="mlogloss",
            random_state=42,
            n_jobs=-1,
        )

    except ImportError:
        print(
            "XGBoost не е инсталиран. "
            "Ќе се прескокне."
        )

    return models


def main():
    warnings.filterwarnings("ignore", category=UserWarning)

    X, metadata = load_combined()

    y_text = (
        metadata["emotion"]
        .astype(str)
        .str.lower()
        .to_numpy()
    )

    labels = sorted(np.unique(y_text))

    label_to_number = {
        label: number
        for number, label in enumerate(labels)
    }

    y_numeric = np.array([
        label_to_number[label]
        for label in y_text
    ])

    groups = metadata["actor_id"].to_numpy()

    dataset_weights = dataset_sample_weights(metadata)

    cv = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    results = []

    for model_name, model in get_models().items():

        fold_f1 = []
        fold_accuracy = []

        print(f"\nТестирање: {model_name}")

        for fold, (train_idx, val_idx) in enumerate(
            cv.split(X, y_numeric, groups),
            start=1,
        ):

            current_model = clone(model)

            if model_name in [
                "Logistic_Regression",
                "SVM_RBF",
            ]:
                final_step = list(
                    current_model.named_steps.keys()
                )[-1]

                current_model.fit(
                    X[train_idx],
                    y_numeric[train_idx],
                    **{
                        f"{final_step}__sample_weight":
                            dataset_weights[train_idx]
                    },
                )

            elif model_name == "MLP":
                current_model.fit(
                    X[train_idx],
                    y_numeric[train_idx],
                )

            else:
                current_model.fit(
                    X[train_idx],
                    y_numeric[train_idx],
                    sample_weight=dataset_weights[train_idx],
                )

            predictions = current_model.predict(
                X[val_idx]
            )

            fold_score = f1_score(
                y_numeric[val_idx],
                predictions,
                average="macro",
                zero_division=0,
            )

            fold_acc = accuracy_score(
                y_numeric[val_idx],
                predictions,
            )

            fold_f1.append(fold_score)
            fold_accuracy.append(fold_acc)

            print(
                f"Fold {fold}: "
                f"Macro F1 = {fold_score:.4f}"
            )

        results.append({
            "model": model_name,
            "cv_macro_f1_mean": np.mean(fold_f1),
            "cv_macro_f1_std": np.std(fold_f1),
            "cv_accuracy_mean": np.mean(fold_accuracy),
        })

    output_dir = make_output_dir(
        "classifier_comparison"
    )

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "cv_macro_f1_mean",
        ascending=False,
    )

    results_df.to_csv(
        output_dir / "classifier_cv_results.csv",
        index=False,
    )

    print("\nКОНЕЧНИ РЕЗУЛТАТИ:")
    print(results_df.to_string(index=False))

    print("\nЗачувано во:")
    print(output_dir)


if __name__ == "__main__":
    main()