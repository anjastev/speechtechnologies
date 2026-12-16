
import pandas as pd
from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.metrics import make_scorer, precision_score, recall_score


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

TRAIN_PATH = (
    PROJECT_ROOT / "data" / "processed" / "MAS"
    / "splits" / "train.csv"
)

REPORT_DIR = (
    PROJECT_ROOT / "data" / "processed" / "MAS"
    / "reports" / "phase5"
)

REPORT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = REPORT_DIR / "class_weight_results.csv"


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 65)
print("PHASE 5.1 - CLASS WEIGHT EXPERIMENTS")
print("=" * 65)

train = pd.read_csv(TRAIN_PATH)

metadata_columns = ["filename", "source_video", "target"]

X = train.drop(columns=metadata_columns)
y = train["target"].astype(str)
groups = train["source_video"].astype(str)


# ============================================================
# VALIDATION
# ============================================================

print("\n--- DATA VALIDATION ---")

assert len(X) == len(y) == len(groups)
assert X.shape[1] == 63
assert X.columns.is_unique
assert not X.isna().any().any()
assert not X.isin([float("inf"), float("-inf")]).any().any()

print("Validation passed!")
print("Training samples:", len(X))
print("Source videos:", groups.nunique())
print("Features:", X.shape[1])


# ============================================================
# CROSS-VALIDATION
# ============================================================

cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scoring = {
    "accuracy": "accuracy",
    "macro_f1": "f1_macro",
    "precision_stress": make_scorer(
        precision_score,
        pos_label="stress",
        zero_division=0
    ),
    "recall_stress": make_scorer(
        recall_score,
        pos_label="stress",
        zero_division=0
    )
}


# ============================================================
# MODEL CONFIGURATIONS
# ============================================================

experiments = {
    "Logistic Regression - Default": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            C=1,
            max_iter=3000,
            class_weight=None
        ))
    ]),

    "Logistic Regression - Balanced": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            C=1,
            max_iter=3000,
            class_weight="balanced"
        ))
    ]),

    "SVM - Default": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", SVC(
            kernel="rbf",
            C=1,
            gamma="scale",
            class_weight=None
        ))
    ]),

    "SVM - Balanced": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", SVC(
            kernel="rbf",
            C=1,
            gamma="scale",
            class_weight="balanced"
        ))
    ])
}


# ============================================================
# RUN EXPERIMENTS
# ============================================================

results = []

for experiment_name, model in experiments.items():

    print("\n" + "=" * 65)
    print(experiment_name)
    print("=" * 65)

    scores = cross_validate(
        model,
        X,
        y,
        groups=groups,
        cv=cv,
        scoring=scoring,
        n_jobs=-1
    )

    result = {
        "model": experiment_name
    }

    for metric in scoring:

        values = scores[f"test_{metric}"]

        mean_value = values.mean()
        std_value = values.std()

        result[f"{metric}_mean"] = mean_value
        result[f"{metric}_std"] = std_value

        print(
            f"{metric}: "
            f"{mean_value:.4f} +/- {std_value:.4f}"
        )

    results.append(result)


# ============================================================
# SAVE RESULTS
# ============================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="macro_f1_mean",
    ascending=False
)

results_df.to_csv(OUTPUT_PATH, index=False)

print("\n" + "=" * 65)
print("FINAL COMPARISON")
print("=" * 65)

print(results_df.to_string(index=False))

print("\nResults saved to:")
print(OUTPUT_PATH)

print("\nPhase 5.1 completed successfully!")
