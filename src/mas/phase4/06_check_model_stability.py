
import pandas as pd

from sklearn.metrics import make_scorer, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedGroupKFold, cross_validate


# --------------------------------------------------
# 1. LOAD TRAINING DATA
# --------------------------------------------------

train = pd.read_csv("data/processed/MAS/splits/train.csv")

metadata_columns = ["filename", "source_video", "target"]

X = train.drop(columns=metadata_columns)
y = train["target"]
groups = train["source_video"]


# --------------------------------------------------
# 2. DATA VALIDATION
# --------------------------------------------------

print("=" * 65)
print("SVM MODEL STABILITY ANALYSIS")
print("=" * 65)

print("\n--- DATA VALIDATION ---")

assert len(X) == len(y) == len(groups), "Inconsistent dataset lengths!"
assert X.shape[1] == 63, f"Expected 63 features, found {X.shape[1]}!"
assert X.columns.is_unique, "Duplicate feature names detected!"
assert not X.isnull().any().any(), "Missing values detected!"
assert not X.isin([float("inf"), float("-inf")]).any().any(), \
    "Infinite values detected!"

print("Feature validation passed!")
print(f"Training samples: {len(X)}")
print(f"Source videos: {groups.nunique()}")
print(f"Number of features: {X.shape[1]}")
print("\nClass distribution:")
print(y.value_counts())


# --------------------------------------------------
# 3. DEFINE SVM MODEL
# --------------------------------------------------

model = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC(
        kernel="rbf",
        C=1,
        gamma="scale",
        class_weight=None
    ))
])


# --------------------------------------------------
# 4. GROUP-AWARE CROSS-VALIDATION
# --------------------------------------------------

cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scoring = {
    "accuracy": "accuracy",
    "f1_macro": "f1_macro",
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

results = cross_validate(
    model,
    X,
    y,
    groups=groups,
    cv=cv,
    scoring=scoring,
    return_train_score=True,
    n_jobs=-1
)


# --------------------------------------------------
# 5. DISPLAY RESULTS PER FOLD
# --------------------------------------------------

print("\n--- MODEL STABILITY ANALYSIS ---")

for i in range(5):
    print(f"\nFold {i + 1}")
    print("Train Accuracy:",
          round(results["train_accuracy"][i], 4))
    print("Validation Accuracy:",
          round(results["test_accuracy"][i], 4))
    print("Validation Macro F1:",
          round(results["test_f1_macro"][i], 4))
    print("Validation Stress Precision:",
          round(results["test_precision_stress"][i], 4))
    print("Validation Stress Recall:",
          round(results["test_recall_stress"][i], 4))


# --------------------------------------------------
# 6. MEAN AND STANDARD DEVIATION
# --------------------------------------------------

print("\n--- MEAN AND STANDARD DEVIATION ---")

for metric in [
    "accuracy",
    "f1_macro",
    "precision_stress",
    "recall_stress"
]:
    values = results[f"test_{metric}"]

    print(
        f"{metric}: "
        f"{values.mean():.4f} +/- {values.std():.4f}"
    )

print(
    "\nTrain Accuracy Mean:",
    round(results["train_accuracy"].mean(), 4)
)

print("\nStability analysis completed successfully!")
