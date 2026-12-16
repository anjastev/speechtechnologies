
from pathlib import Path
import json

import joblib
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)


# --------------------------------------------------
# 1. ПАТЕКИ
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "data" / "processed" / "RAVDESS" / "common_features.csv"

BASELINE_MODEL_PATH = ROOT / "models" / "ravdess_common_svm.joblib"
OPTIMIZED_MODEL_PATH = ROOT / "models" / "ravdess_common_svm_optimized.joblib"

OUTPUT_DIR = ROOT / "data" / "processed" / "RAVDESS"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. ВЧИТУВАЊЕ НА ПОДАТОЦИТЕ И МОДЕЛИТЕ
# --------------------------------------------------

print("Loading RAVDESS dataset...")

df = pd.read_csv(DATA_PATH)

baseline_bundle = joblib.load(BASELINE_MODEL_PATH)
optimized_bundle = joblib.load(OPTIMIZED_MODEL_PATH)

baseline_model = baseline_bundle["model"]
optimized_model = optimized_bundle["model"]

print(f"Dataset shape: {df.shape}")


# --------------------------------------------------
# 3. ПОДЕЛБА НА ИСТИ ТРЕНИНГ И ТЕСТ ПОДАТОЦИ
# --------------------------------------------------

# Ги користиме истите параметри како кај baseline моделот.
# На овој начин двата модели се тестираат врз исти актери.

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

indices = list(
    splitter.split(
        df,
        df["emotion"],
        groups=df["actor_id"]
    )
)

train_indices, test_indices = indices[0]

test_df = df.iloc[test_indices].copy()

y_test = test_df["emotion"]

train_actors = set(df.iloc[train_indices]["actor_id"])
test_actors = set(test_df["actor_id"])

assert train_actors.isdisjoint(test_actors), (
    "ERROR: There is actor overlap between training and test data!"
)

print(f"Training recordings: {len(train_indices)}")
print(f"Testing recordings: {len(test_indices)}")
print(f"Training actors: {len(train_actors)}")
print(f"Testing actors: {len(test_actors)}")


# --------------------------------------------------
# 4. ПРЕДВИДУВАЊА СО ДВАТА МОДЕЛИ
# --------------------------------------------------

models = {
    "Baseline": baseline_bundle,
    "Optimized": optimized_bundle,
}

all_metrics = []
all_class_reports = []
all_confusion_matrices = []
all_prediction_distributions = []

labels = sorted(df["emotion"].unique())

for model_name, bundle in models.items():

    print(f"\nEvaluating {model_name} model...")

    model = bundle["model"]
    feature_columns = bundle["feature_columns"]

    X_test = test_df[feature_columns]

    predictions = model.predict(X_test)

    # Главни метрики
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

    all_metrics.append({
        "model": model_name,
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
    })

    # Извештај за секоја емоција
    report = classification_report(
        y_test,
        predictions,
        labels=labels,
        output_dict=True,
        zero_division=0
    )

    for emotion in labels:
        all_class_reports.append({
            "model": model_name,
            "emotion": emotion,
            "precision": report[emotion]["precision"],
            "recall": report[emotion]["recall"],
            "f1_score": report[emotion]["f1-score"],
            "support": report[emotion]["support"],
        })

    # Confusion matrix
    cm = confusion_matrix(
        y_test,
        predictions,
        labels=labels
    )

    for i, true_emotion in enumerate(labels):
        for j, predicted_emotion in enumerate(labels):
            all_confusion_matrices.append({
                "model": model_name,
                "true_emotion": true_emotion,
                "predicted_emotion": predicted_emotion,
                "count": int(cm[i, j]),
            })

    # Распределба на предвидените емоции
    prediction_counts = (
        pd.Series(predictions)
        .value_counts()
        .reindex(labels, fill_value=0)
    )

    for emotion in labels:
        count = int(prediction_counts[emotion])

        all_prediction_distributions.append({
            "model": model_name,
            "predicted_emotion": emotion,
            "count": count,
            "percentage": count / len(predictions) * 100,
        })

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro Precision: {macro_precision:.4f}")
    print(f"Macro Recall: {macro_recall:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")


# --------------------------------------------------
# 5. ЗАЧУВУВАЊЕ НА РЕЗУЛТАТИТЕ
# --------------------------------------------------

metrics_df = pd.DataFrame(all_metrics)
class_report_df = pd.DataFrame(all_class_reports)
confusion_df = pd.DataFrame(all_confusion_matrices)
distribution_df = pd.DataFrame(all_prediction_distributions)

metrics_df.to_csv(
    OUTPUT_DIR / "svm_model_comparison_metrics.csv",
    index=False
)

class_report_df.to_csv(
    OUTPUT_DIR / "svm_model_comparison_per_class.csv",
    index=False
)

confusion_df.to_csv(
    OUTPUT_DIR / "svm_model_comparison_confusion_matrices.csv",
    index=False
)

distribution_df.to_csv(
    OUTPUT_DIR / "svm_model_comparison_prediction_distribution.csv",
    index=False
)


# --------------------------------------------------
# 6. СПОРЕДБА НА РЕЗУЛТАТИТЕ
# --------------------------------------------------

baseline_results = metrics_df[
    metrics_df["model"] == "Baseline"
].iloc[0]

optimized_results = metrics_df[
    metrics_df["model"] == "Optimized"
].iloc[0]

comparison = {
    "accuracy_difference": (
        optimized_results["accuracy"] - baseline_results["accuracy"]
    ),
    "macro_precision_difference": (
        optimized_results["macro_precision"] - baseline_results["macro_precision"]
    ),
    "macro_recall_difference": (
        optimized_results["macro_recall"] - baseline_results["macro_recall"]
    ),
    "macro_f1_difference": (
        optimized_results["macro_f1"] - baseline_results["macro_f1"]
    ),
}

with open(
    OUTPUT_DIR / "svm_model_comparison_differences.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(comparison, file, indent=4)


# --------------------------------------------------
# 7. ПРИКАЗ НА РЕЗУЛТАТИТЕ
# --------------------------------------------------

print("\n" + "=" * 55)
print("BASELINE VS OPTIMIZED SVM")
print("=" * 55)

print(metrics_df.to_string(index=False))

print("\nMetric differences (Optimized - Baseline):")

for metric, difference in comparison.items():
    print(f"{metric}: {difference:+.4f}")

print("\nPer-emotion comparison:")
print(
    class_report_df.pivot(
        index="emotion",
        columns="model",
        values="f1_score"
    ).to_string()
)

print("\nAll comparison files saved in:")
print(OUTPUT_DIR)

print("\nComparison completed successfully!")
