
import pandas as pd
from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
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

OUTPUT_PATH = REPORT_DIR / "model_configuration_results.csv"


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("PHASE 5.2 - MODEL CONFIGURATION COMPARISON")
print("=" * 70)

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
# DEFINE CONFIGURATIONS
# ============================================================

experiments = []


# Logistic Regression configurations

for C in [0.01, 0.1, 1, 10, 100]:

    for class_weight in [None, "balanced"]:

        model = Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                C=C,
                max_iter=3000,
                class_weight=class_weight
            ))
        ])

        experiments.append({
            "name": f"LogisticRegression_C{C}_weight{class_weight}",
            "model_type": "Logistic Regression",
            "C": C,
            "gamma": "N/A",
            "class_weight": str(class_weight),
            "model": model
        })


# SVM configurations

for C in [0.1, 1, 10]:

    for gamma in ["scale", "auto"]:

        for class_weight in [None, "balanced"]:

            model = Pipeline([
                ("scaler", StandardScaler()),
                ("classifier", SVC(
                    kernel="rbf",
                    C=C,
                    gamma=gamma,
                    class_weight=class_weight
                ))
            ])

            experiments.append({
                "name": f"SVM_C{C}_gamma{gamma}_weight{class_weight}",
                "model_type": "SVM",
                "C": C,
                "gamma": gamma,
                "class_weight": str(class_weight),
                "model": model
            })


# ============================================================
# RUN EXPERIMENTS
# ============================================================

results = []

for index, experiment in enumerate(experiments, start=1):

    print("\n" + "=" * 70)
    print(f"Experiment {index}/{len(experiments)}")
    print(experiment["name"])
    print("=" * 70)

    scores = cross_validate(
        experiment["model"],
        X,
        y,
        groups=groups,
        cv=cv,
        scoring=scoring,
        n_jobs=-1
    )

    result = {
        "model": experiment["model_type"],
        "configuration": experiment["name"],
        "C": experiment["C"],
        "gamma": experiment["gamma"],
        "class_weight": experiment["class_weight"]
    }

    for metric in scoring:

        values = scores[f"test_{metric}"]

        result[f"{metric}_mean"] = values.mean()
        result[f"{metric}_std"] = values.std()

        print(
            f"{metric}: "
            f"{values.mean():.4f} +/- {values.std():.4f}"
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

print("\n" + "=" * 70)
print("FINAL MODEL CONFIGURATION RANKING")
print("=" * 70)

print(
    results_df[
        [
            "model",
            "configuration",
            "accuracy_mean",
            "macro_f1_mean",
            "macro_f1_std",
            "precision_stress_mean",
            "recall_stress_mean"
        ]
    ].to_string(index=False)
)

print("\nTotal configurations tested:", len(experiments))
print("\nResults saved to:")
print(OUTPUT_PATH)

print("\nPhase 5.2 completed successfully!")
