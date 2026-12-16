
from pathlib import Path

import pandas as pd

from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score


# --------------------------------------------------
# 1. PATHS AND SETTINGS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    ROOT / "data" / "processed" / "RAVDESS" / "common_features.csv"
)

OUTPUT_DIR = ROOT / "data" / "processed" / "RAVDESS"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

N_SPLITS = 10
TEST_SIZE = 0.2
RANDOM_STATE = 42


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

print("Loading RAVDESS dataset...")

df = pd.read_csv(DATA_PATH)

feature_columns = [
    column
    for column in df.columns
    if column.endswith("_mean") or column.endswith("_std")
]

X = df[feature_columns]
y = df["emotion"]
groups = df["actor_id"]

print(f"Total recordings: {len(df)}")
print(f"Number of actors: {groups.nunique()}")
print(f"Number of features: {len(feature_columns)}")


# --------------------------------------------------
# 3. DEFINE MODELS
# --------------------------------------------------

model_parameters = {
    "Baseline": {
        "C": 3,
        "gamma": "scale",
    },
    "Optimized": {
        "C": 3,
        "gamma": 0.01,
    },
}


def create_model(C, gamma):
    return Pipeline([
        ("scaler", StandardScaler()),
        (
            "svc",
            SVC(
                kernel="rbf",
                C=C,
                gamma=gamma,
                class_weight="balanced",
            ),
        ),
    ])


# --------------------------------------------------
# 4. GENERATE REPEATED ACTOR-BASED SPLITS
# --------------------------------------------------

splitter = GroupShuffleSplit(
    n_splits=N_SPLITS,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
)

results = []

print("\nStarting repeated actor-independent evaluation...")


# --------------------------------------------------
# 5. TRAIN AND EVALUATE BOTH MODELS
# --------------------------------------------------

for split_number, (train_idx, test_idx) in enumerate(
    splitter.split(X, y, groups),
    start=1,
):

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    train_actors = set(groups.iloc[train_idx])
    test_actors = set(groups.iloc[test_idx])

    # Проверка дека нема преклопување на актери
    assert train_actors.isdisjoint(test_actors)

    print(f"\nSplit {split_number}/{N_SPLITS}")
    print(f"Training recordings: {len(train_idx)}")
    print(f"Testing recordings: {len(test_idx)}")
    print(f"Training actors: {len(train_actors)}")
    print(f"Testing actors: {len(test_actors)}")

    for model_name, parameters in model_parameters.items():

        model = create_model(
            C=parameters["C"],
            gamma=parameters["gamma"],
        )

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)

        macro_f1 = f1_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0,
        )

        results.append({
            "split": split_number,
            "model": model_name,
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "train_actors": len(train_actors),
            "test_actors": len(test_actors),
            "train_recordings": len(train_idx),
            "test_recordings": len(test_idx),
        })

        print(
            f"{model_name}: "
            f"Accuracy={accuracy:.4f}, "
            f"Macro F1={macro_f1:.4f}"
        )


# --------------------------------------------------
# 6. SAVE RESULTS FOR EVERY SPLIT
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_path = OUTPUT_DIR / "repeated_splits_results.csv"

results_df.to_csv(results_path, index=False)


# --------------------------------------------------
# 7. CALCULATE AVERAGE AND STANDARD DEVIATION
# --------------------------------------------------

summary_df = (
    results_df
    .groupby("model")[["accuracy", "macro_f1"]]
    .agg(["mean", "std"])
)

summary_df.columns = [
    f"{metric}_{statistic}"
    for metric, statistic in summary_df.columns
]

summary_df = summary_df.reset_index()

summary_path = OUTPUT_DIR / "repeated_splits_summary.csv"

summary_df.to_csv(summary_path, index=False)


# --------------------------------------------------
# 8. COMPARE BASELINE AND OPTIMIZED MODELS
# --------------------------------------------------

baseline = summary_df[
    summary_df["model"] == "Baseline"
].iloc[0]

optimized = summary_df[
    summary_df["model"] == "Optimized"
].iloc[0]

print("\n" + "=" * 65)
print("REPEATED ACTOR-INDEPENDENT EVALUATION")
print("=" * 65)

print("\nIndividual split results:")
print(results_df.to_string(index=False))

print("\nAverage results (mean and standard deviation):")
print(summary_df.to_string(index=False))

print("\nOptimized - Baseline:")

accuracy_difference = (
    optimized["accuracy_mean"] - baseline["accuracy_mean"]
)

f1_difference = (
    optimized["macro_f1_mean"] - baseline["macro_f1_mean"]
)

print(f"Accuracy difference: {accuracy_difference:+.4f}")
print(f"Macro F1 difference: {f1_difference:+.4f}")


# --------------------------------------------------
# 9. FINAL INTERPRETATION
# --------------------------------------------------

if f1_difference > 0:
    print("\nOptimized model has higher average Macro F1.")
elif f1_difference < 0:
    print("\nBaseline model has higher average Macro F1.")
else:
    print("\nBoth models have the same average Macro F1.")

print("\nSaved files:")
print(results_path)
print(summary_path)

print("\nRepeated evaluation completed successfully!")
