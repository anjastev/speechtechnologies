
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

EMOTIONS = [
    "angry",
    "disgust",
    "fearful",
    "happy",
    "neutral",
    "sad"
]

CLASS_TO_ID = {
    emotion: index
    for index, emotion in enumerate(EMOTIONS)
}

TRAIN_ROOT = (
    ROOT / "data/processed/COMBINED/wav2vec2/"
    "embedding_variants/WavLM_base_plus"
)

TESS_ROOT = ROOT / "data/processed/TESS/WavLM_base_plus"

OUTPUT_DIR = TESS_ROOT / "classifier_comparison"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# LOAD TRAINING DATA
# ============================================================

print("\nLoading combined training data...")

ravdess_embeddings = np.load(
    TRAIN_ROOT / "RAVDESS/mean_std_1536.npy"
)

cremad_embeddings = np.load(
    TRAIN_ROOT / "CREMA-D/mean_std_1536.npy"
)

ravdess_metadata = pd.read_csv(
    TRAIN_ROOT / "RAVDESS/metadata.csv"
)

cremad_metadata = pd.read_csv(
    TRAIN_ROOT / "CREMA-D/metadata.csv"
)

if len(ravdess_embeddings) != len(ravdess_metadata):
    raise ValueError("RAVDESS embeddings and metadata do not match.")

if len(cremad_embeddings) != len(cremad_metadata):
    raise ValueError("CREMA-D embeddings and metadata do not match.")

X_train = np.vstack([
    ravdess_embeddings,
    cremad_embeddings
])

train_metadata = pd.concat(
    [ravdess_metadata, cremad_metadata],
    ignore_index=True
)

train_metadata = train_metadata[
    train_metadata["emotion"].isin(EMOTIONS)
].reset_index(drop=True)

# Keep embeddings aligned with metadata filtering
train_mask = np.concatenate([
    ravdess_metadata["emotion"].isin(EMOTIONS).to_numpy(),
    cremad_metadata["emotion"].isin(EMOTIONS).to_numpy()
])

X_train = X_train[train_mask]

y_train = np.array([
    CLASS_TO_ID[emotion]
    for emotion in train_metadata["emotion"]
])

print("Training samples:", len(X_train))
print("Training features:", X_train.shape[1])
print("Training actors:", train_metadata["actor_id"].nunique())

print("\nTraining emotion distribution:")
print(train_metadata["emotion"].value_counts().sort_index())


# ============================================================
# LOAD TESS TEST DATA
# ============================================================

print("\nLoading TESS evaluation data...")

X_test = np.load(TESS_ROOT / "embeddings.npy")

test_metadata = pd.read_csv(
    TESS_ROOT / "metadata.csv"
)

if len(X_test) != len(test_metadata):
    raise ValueError("TESS embeddings and metadata do not match.")

test_mask = test_metadata["emotion"].isin(EMOTIONS).to_numpy()

X_test = X_test[test_mask]

test_metadata = (
    test_metadata.loc[test_mask]
    .reset_index(drop=True)
)

y_test = np.array([
    CLASS_TO_ID[emotion]
    for emotion in test_metadata["emotion"]
])

print("TESS test samples:", len(X_test))
print("TESS features:", X_test.shape[1])


# ============================================================
# DEFINE CLASSIFIERS
# ============================================================

models = {
    "Logistic_Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            C=1.0,
            max_iter=3000,
            class_weight="balanced",
            random_state=42
        ))
    ]),

    "SVM": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            class_weight="balanced"
        ))
    ]),

    "MLP": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", MLPClassifier(
            hidden_layer_sizes=(256, 128),
            alpha=0.001,
            learning_rate_init=0.001,
            max_iter=250,
            early_stopping=True,
            random_state=42
        ))
    ])
}


# ============================================================
# TRAIN AND EVALUATE
# ============================================================

results = []
all_predictions = []

for model_name, model in models.items():

    print("\n" + "=" * 65)
    print(f"TRAINING: {model_name}")
    print("=" * 65)

    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")

        model.fit(X_train, y_train)

        for warning in caught_warnings:
            print("Warning:", warning.message)

    print("Training completed.")

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    macro_precision = precision_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    macro_recall = recall_score(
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

    print("\nRESULTS")
    print(f"Accuracy:        {accuracy:.4f}")
    print(f"Macro Precision: {macro_precision:.4f}")
    print(f"Macro Recall:    {macro_recall:.4f}")
    print(f"Macro F1:        {macro_f1:.4f}")

    print("\nClassification Report:")

    report = classification_report(
        y_test,
        predictions,
        labels=list(range(len(EMOTIONS))),
        target_names=EMOTIONS,
        zero_division=0
    )

    print(report)

    # Save model
    joblib.dump(
        model,
        OUTPUT_DIR / f"{model_name}.joblib"
    )

    # Save classification report
    with open(
        OUTPUT_DIR / f"{model_name}_report.txt",
        "w",
        encoding="utf-8"
    ) as file:
        file.write(report)

    # Save confusion matrix
    cm = confusion_matrix(
        y_test,
        predictions,
        labels=list(range(len(EMOTIONS)))
    )

    cm_df = pd.DataFrame(
        cm,
        index=EMOTIONS,
        columns=EMOTIONS
    )

    cm_df.to_csv(
        OUTPUT_DIR / f"{model_name}_confusion_matrix.csv"
    )

    # Save confusion matrix image
    fig, ax = plt.subplots(figsize=(8, 6))

    image = ax.imshow(cm, cmap="Blues")

    ax.set_title(f"{model_name} - TESS Confusion Matrix")
    ax.set_xlabel("Predicted emotion")
    ax.set_ylabel("True emotion")

    ax.set_xticks(range(len(EMOTIONS)))
    ax.set_yticks(range(len(EMOTIONS)))

    ax.set_xticklabels(EMOTIONS, rotation=45)
    ax.set_yticklabels(EMOTIONS)

    for i in range(len(EMOTIONS)):
        for j in range(len(EMOTIONS)):
            ax.text(
                j, i, cm[i, j],
                ha="center",
                va="center",
                color="black"
            )

    fig.colorbar(image)
    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / f"{model_name}_confusion_matrix.png",
        dpi=300
    )

    plt.close(fig)

    # Save predictions
    prediction_df = test_metadata.copy()

    prediction_df["true_emotion"] = [
        EMOTIONS[index] for index in y_test
    ]

    prediction_df["predicted_emotion"] = [
        EMOTIONS[index] for index in predictions
    ]

    prediction_df["model"] = model_name

    prediction_df.to_csv(
        OUTPUT_DIR / f"{model_name}_predictions.csv",
        index=False
    )

    all_predictions.append(prediction_df)

    results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Macro_Precision": macro_precision,
        "Macro_Recall": macro_recall,
        "Macro_F1": macro_f1
    })


# ============================================================
# SAVE COMPARISON
# ============================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Macro_F1",
    ascending=False
)

results_df.to_csv(
    OUTPUT_DIR / "classifier_comparison_results.csv",
    index=False
)

combined_predictions = pd.concat(
    all_predictions,
    ignore_index=True
)

combined_predictions.to_csv(
    OUTPUT_DIR / "all_predictions.csv",
    index=False
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("WAVLM CLASSIFIER COMPARISON ON TESS")
print("=" * 65)

print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

best_model = results_df.iloc[0]

print("\nBEST CLASSIFIER:", best_model["Model"])
print(f"Best Accuracy: {best_model['Accuracy']:.4f}")
print(f"Best Macro F1: {best_model['Macro_F1']:.4f}")

print("\nEvaluation completed.")
print("Results saved to:", OUTPUT_DIR)
