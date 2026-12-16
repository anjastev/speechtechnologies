
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# ============================================================
# 1. PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "processed" / "VerBIO" / "regression"

TRAIN_PATH = DATA_DIR / "verbio_regression_train.csv"
TEST_PATH = DATA_DIR / "verbio_regression_test.csv"
FEATURES_PATH = DATA_DIR / "verbio_regression_feature_columns.txt"

MODEL_DIR = ROOT / "models" / "verbio" / "regression"
REPORT_DIR = ROOT / "reports" / "verbio" / "regression"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. CONFIGURATION
# ============================================================

TARGET = "fused_mean"
GROUP = "participant"

RANDOM_STATE = 42
CV_SPLITS = 5


# ============================================================
# 3. METRICS
# ============================================================

def calculate_metrics(y_true, y_pred):
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "R2": r2_score(y_true, y_pred),
    }


# ============================================================
# 4. LOAD DATA
# ============================================================

print("=" * 70)
print("VERBIO - REGRESSION MODEL TRAINING")
print("=" * 70)

for path in [TRAIN_PATH, TEST_PATH, FEATURES_PATH]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Required file not found: {path}\n"
            "Run Script 12 first."
        )

train_df = pd.read_csv(TRAIN_PATH, low_memory=False)
test_df = pd.read_csv(TEST_PATH, low_memory=False)

feature_columns = [
    line.strip()
    for line in FEATURES_PATH.read_text(
        encoding="utf-8"
    ).splitlines()
    if line.strip()
]

print("Train rows:", len(train_df))
print("Test rows:", len(test_df))
print("Features:", len(feature_columns))


# ============================================================
# 5. VALIDATE DATA
# ============================================================

for column in feature_columns + [TARGET, GROUP]:
    if column not in train_df.columns:
        raise ValueError(f"Train column missing: {column}")

    if column not in test_df.columns:
        raise ValueError(f"Test column missing: {column}")

X_train = train_df[feature_columns].astype(float)
X_test = test_df[feature_columns].astype(float)

y_train = train_df[TARGET].astype(float)
y_test = test_df[TARGET].astype(float)

groups = train_df[GROUP].astype(str)

train_participants = set(groups)
test_participants = set(test_df[GROUP].astype(str))

if train_participants.intersection(test_participants):
    raise ValueError("Participant overlap between train and test.")

if not np.isfinite(X_train.to_numpy()).all():
    raise ValueError("Non-finite train feature values detected.")

if not np.isfinite(X_test.to_numpy()).all():
    raise ValueError("Non-finite test feature values detected.")

if not np.isfinite(y_train.to_numpy()).all():
    raise ValueError("Invalid train target values detected.")

if not np.isfinite(y_test.to_numpy()).all():
    raise ValueError("Invalid test target values detected.")

if not y_train.between(0, 1).all():
    raise ValueError("Train target outside [0, 1].")

if not y_test.between(0, 1).all():
    raise ValueError("Test target outside [0, 1].")

if len(feature_columns) != 63:
    raise ValueError(
        f"Expected 63 features, got {len(feature_columns)}."
    )

if groups.nunique() < CV_SPLITS:
    raise ValueError("Not enough participants for GroupKFold.")


# ============================================================
# 6. DEFINE MODELS
# ============================================================

models = {
    "LinearRegression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ]),

    "RandomForestRegressor": RandomForestRegressor(
        n_estimators=300,
        max_features=1.0,
        min_samples_leaf=2,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
}


# ============================================================
# 7. GROUP CROSS-VALIDATION ON TRAIN
# ============================================================

print("\n" + "=" * 70)
print("GROUP CROSS-VALIDATION")
print("=" * 70)

group_cv = GroupKFold(n_splits=CV_SPLITS)

scoring = {
    "mae": "neg_mean_absolute_error",
    "rmse": "neg_root_mean_squared_error",
    "r2": "r2",
}

cv_results = []

for model_name, model in models.items():

    print(f"\nEvaluating: {model_name}")

    scores = cross_validate(
        model,
        X_train,
        y_train,
        groups=groups,
        cv=group_cv,
        scoring=scoring,
        n_jobs=1,
        return_train_score=False
    )

    fold_mae = -scores["test_mae"]
    fold_rmse = -scores["test_rmse"]
    fold_r2 = scores["test_r2"]

    for fold in range(CV_SPLITS):
        cv_results.append({
            "model": model_name,
            "fold": fold + 1,
            "MAE": fold_mae[fold],
            "RMSE": fold_rmse[fold],
            "R2": fold_r2[fold],
        })

    print(
        f"Mean MAE:  {fold_mae.mean():.6f} "
        f"+/- {fold_mae.std():.6f}"
    )
    print(
        f"Mean RMSE: {fold_rmse.mean():.6f} "
        f"+/- {fold_rmse.std():.6f}"
    )
    print(
        f"Mean R2:   {fold_r2.mean():.6f} "
        f"+/- {fold_r2.std():.6f}"
    )


cv_df = pd.DataFrame(cv_results)

cv_df.to_csv(
    REPORT_DIR / "verbio_regression_cv_fold_results.csv",
    index=False
)

cv_summary = (
    cv_df.groupby("model")
    .agg(
        MAE_mean=("MAE", "mean"),
        MAE_std=("MAE", "std"),
        RMSE_mean=("RMSE", "mean"),
        RMSE_std=("RMSE", "std"),
        R2_mean=("R2", "mean"),
        R2_std=("R2", "std"),
    )
    .reset_index()
)

cv_summary.to_csv(
    REPORT_DIR / "verbio_regression_cv_summary.csv",
    index=False
)

print("\nCV SUMMARY:")
print(cv_summary.to_string(index=False))


# ============================================================
# 8. FINAL TRAINING AND TEST EVALUATION
# ============================================================

print("\n" + "=" * 70)
print("FINAL TEST EVALUATION")
print("=" * 70)

test_results = []
all_predictions = {}

for model_name, model in models.items():

    print(f"\nTraining final model: {model_name}")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    # The target is defined in [0, 1].
    # Clipping is applied only to predicted values for reporting.
    predictions_clipped = np.clip(predictions, 0.0, 1.0)

    metrics = calculate_metrics(
        y_test,
        predictions_clipped
    )

    test_results.append({
        "model": model_name,
        **metrics
    })

    all_predictions[model_name] = predictions_clipped

    print(f"MAE:  {metrics['MAE']:.6f}")
    print(f"RMSE: {metrics['RMSE']:.6f}")
    print(f"R2:   {metrics['R2']:.6f}")

    model_path = MODEL_DIR / f"{model_name.lower()}.joblib"

    joblib.dump(
        {
            "model": model,
            "feature_columns": feature_columns,
            "target": TARGET,
            "model_name": model_name,
        },
        model_path
    )

    print("Saved model:", model_path)


test_metrics_df = pd.DataFrame(test_results)

test_metrics_df.to_csv(
    REPORT_DIR / "verbio_regression_test_metrics.csv",
    index=False
)


# ============================================================
# 9. SAVE PREDICTIONS
# ============================================================

prediction_df = test_df[
    [
        col for col in [
            "session",
            "participant",
            "split",
            "window_index",
            "start_sec",
            "end_sec",
            "fused_mean"
        ]
        if col in test_df.columns
    ]
].copy()

for model_name, predictions in all_predictions.items():
    prediction_df[
        f"{model_name}_prediction"
    ] = predictions

    prediction_df[
        f"{model_name}_absolute_error"
    ] = np.abs(
        y_test.to_numpy() - predictions
    )

prediction_path = (
    REPORT_DIR / "verbio_regression_test_predictions.csv"
)

prediction_df.to_csv(
    prediction_path,
    index=False
)


# ============================================================
# 10. PREDICTION PLOTS
# ============================================================

for model_name, predictions in all_predictions.items():

    # Actual vs predicted.
    plt.figure(figsize=(8, 7))

    plt.scatter(
        y_test,
        predictions,
        alpha=0.35
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--"
    )

    plt.xlim(0, 1)
    plt.ylim(0, 1)

    plt.xlabel("Actual fused_mean")
    plt.ylabel("Predicted fused_mean")
    plt.title(f"{model_name}: Actual vs Predicted")
    plt.grid(alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / f"{model_name.lower()}_actual_vs_predicted.png",
        dpi=150
    )

    plt.close()

    # Residual distribution.
    residuals = y_test.to_numpy() - predictions

    plt.figure(figsize=(8, 5))

    plt.hist(
        residuals,
        bins=40
    )

    plt.axvline(
        0,
        linestyle="--"
    )

    plt.xlabel("Residual (actual - predicted)")
    plt.ylabel("Frequency")
    plt.title(f"{model_name}: Residual Distribution")
    plt.grid(alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / f"{model_name.lower()}_residual_distribution.png",
        dpi=150
    )

    plt.close()


# ============================================================
# 11. RANDOM FOREST FEATURE IMPORTANCE
# ============================================================

rf_model = models["RandomForestRegressor"]

importance_df = pd.DataFrame({
    "feature": feature_columns,
    "importance": rf_model.feature_importances_
}).sort_values(
    "importance",
    ascending=False
)

importance_df.to_csv(
    REPORT_DIR / "verbio_rf_feature_importance.csv",
    index=False
)

plt.figure(figsize=(10, 8))

top_features = importance_df.head(20).sort_values(
    "importance",
    ascending=True
)

plt.barh(
    top_features["feature"],
    top_features["importance"]
)

plt.xlabel("Feature importance")
plt.title("VerBIO Random Forest - Top 20 Features")
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "verbio_rf_top20_feature_importance.png",
    dpi=150
)

plt.close()


# ============================================================
# 12. GENERATE REPORT
# ============================================================

best_model = test_metrics_df.sort_values(
    "MAE",
    ascending=True
).iloc[0]

report_lines = [
    "VERBIO CONTINUOUS STRESS REGRESSION",
    "=" * 70,
    f"Train windows: {len(train_df)}",
    f"Test windows: {len(test_df)}",
    f"Audio features: {len(feature_columns)}",
    f"Train participants: {len(train_participants)}",
    f"Test participants: {len(test_participants)}",
    f"Participant overlap: {len(train_participants.intersection(test_participants))}",
    "",
    "Target:",
    "fused_mean - continuous stress annotation in [0, 1]",
    "",
    "Cross-validation:",
    "GroupKFold with participant groups",
    f"Number of folds: {CV_SPLITS}",
    "",
    "CV summary:",
    cv_summary.to_string(index=False),
    "",
    "Independent test metrics:",
    test_metrics_df.to_string(index=False),
    "",
    f"Best model by test MAE: {best_model['model']}",
    f"Best test MAE: {best_model['MAE']:.6f}",
    f"Best test RMSE: {best_model['RMSE']:.6f}",
    f"Best test R2: {best_model['R2']:.6f}",
    "",
    "Important notes:",
    "- Test set was not used for hyperparameter tuning.",
    "- Predictions were clipped to [0, 1] for reporting.",
    "- Results are regression estimates of continuous VerBIO annotations.",
    "- Model performance does not establish direct measurement of a person's true internal stress state.",
]

report_path = REPORT_DIR / "verbio_regression_final_report.txt"

report_path.write_text(
    "\n".join(report_lines),
    encoding="utf-8"
)


# ============================================================
# 13. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("FINAL TEST RESULTS")
print("=" * 70)

print(test_metrics_df.to_string(index=False))

print("\nSaved predictions:")
print(prediction_path)

print("\nReports directory:")
print(REPORT_DIR)

print("\nModels directory:")
print(MODEL_DIR)

print("\nVerBIO regression modeling completed successfully.")
