import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

IEMOCAP_FEATURES_PATH = (
    ROOT / "data" / "processed" / "IEMOCAP" /
    "iemocap_utterance_features.csv"
)

MAS_MODEL_PATH = (
    ROOT / "models" / "mas" / "phase7" /
    "random_forest.joblib"
)

MAS_METADATA_PATH = (
    ROOT / "models" / "mas" / "phase7" /
    "random_forest_metadata.json"
)

VERBIO_MODEL_PATH = (
    ROOT / "models" / "verbio" / "regression" /
    "randomforestregressor.joblib"
)

OUTPUT_PATH = (
    ROOT / "data" / "processed" / "IEMOCAP" /
    "iemocap_stress_predictions.csv"
)

REPORT_PATH = (
    ROOT / "reports" / "iemocap" /
    "iemocap_stress_prediction_report.txt"
)


def main():
    print("=" * 70)
    print("IEMOCAP STRESS PREDICTION")
    print("=" * 70)

    # ---------------------------------------------------------
    # 1. LOAD IEMOCAP FEATURES
    # ---------------------------------------------------------

    print("\n[1/7] Loading IEMOCAP features...")

    df = pd.read_csv(IEMOCAP_FEATURES_PATH)

    print(f"IEMOCAP utterances: {len(df)}")

    # ---------------------------------------------------------
    # 2. LOAD MODEL METADATA AND FEATURE LISTS
    # ---------------------------------------------------------

    print("\n[2/7] Loading model metadata...")

    with open(MAS_METADATA_PATH, "r", encoding="utf-8") as file:
        mas_metadata = json.load(file)

    mas_features = mas_metadata["feature_columns"]

    verbio_bundle = joblib.load(VERBIO_MODEL_PATH)

    if not isinstance(verbio_bundle, dict):
        raise TypeError(
            "VerBIO model file must contain a dictionary."
        )

    required_keys = {
        "model",
        "feature_columns",
        "target",
        "model_name"
    }

    missing_keys = required_keys - set(verbio_bundle.keys())

    if missing_keys:
        raise ValueError(
            f"Missing keys in VerBIO model bundle: {missing_keys}"
        )

    verbio_model = verbio_bundle["model"]
    verbio_features = verbio_bundle["feature_columns"]

    print(f"MAS features: {len(mas_features)}")
    print(f"VerBIO features: {len(verbio_features)}")
    print(f"VerBIO target: {verbio_bundle['target']}")

    # ---------------------------------------------------------
    # 3. VALIDATE FEATURE ORDER
    # ---------------------------------------------------------

    print("\n[3/7] Validating feature columns...")

    if mas_features != verbio_features:
        raise ValueError(
            "MAS and VerBIO feature columns do not match."
        )

    feature_columns = verbio_features

    missing_features = [
        column for column in feature_columns
        if column not in df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing IEMOCAP features: {missing_features}"
        )

    X = df[feature_columns].copy()

    X = X.apply(pd.to_numeric, errors="coerce")

    if X.isna().any().any():
        raise ValueError(
            "Feature matrix contains missing or non-numeric values."
        )

    if not np.isfinite(X.to_numpy()).all():
        raise ValueError(
            "Feature matrix contains infinite values."
        )

    print(f"Validated features: {X.shape[1]}")

    # ---------------------------------------------------------
    # 4. LOAD MAS MODEL
    # ---------------------------------------------------------

    print("\n[4/7] Loading trained models...")

    mas_model = joblib.load(MAS_MODEL_PATH)

    print("MAS Random Forest loaded.")
    print("VerBIO Random Forest Regressor loaded.")

    if hasattr(mas_model, "n_features_in_"):
        if mas_model.n_features_in_ != len(feature_columns):
            raise ValueError(
                "MAS model feature count does not match."
            )

    if hasattr(verbio_model, "n_features_in_"):
        if verbio_model.n_features_in_ != len(feature_columns):
            raise ValueError(
                "VerBIO model feature count does not match."
            )

    # ---------------------------------------------------------
    # 5. MAS BINARY STRESS PREDICTION
    # ---------------------------------------------------------

    print("\n[5/7] Predicting binary stress with MAS...")

    mas_predictions = mas_model.predict(X)

    mas_probabilities = mas_model.predict_proba(X)

    mas_classes = list(mas_model.classes_)

    if "stress" not in mas_classes:
        raise ValueError(
            "MAS model does not contain the 'stress' class."
        )

    stress_index = mas_classes.index("stress")

    stress_probabilities = mas_probabilities[:, stress_index]

    print("MAS predictions completed.")

    # ---------------------------------------------------------
    # 6. VERBIO CONTINUOUS STRESS PREDICTION
    # ---------------------------------------------------------

    print("\n[6/7] Predicting continuous stress with VerBIO...")

    verbio_raw_predictions = verbio_model.predict(X)

    verbio_clipped_predictions = np.clip(
        verbio_raw_predictions,
        0.0,
        1.0
    )

    outside_range = np.sum(
        (verbio_raw_predictions < 0) |
        (verbio_raw_predictions > 1)
    )

    print("VerBIO predictions completed.")

    # ---------------------------------------------------------
    # 7. SAVE PREDICTIONS
    # ---------------------------------------------------------

    print("\n[7/7] Saving predictions...")

    results = df.copy()

    results["mas_stress_prediction"] = mas_predictions
    results["mas_stress_probability"] = stress_probabilities

    results["verbio_stress_prediction_raw"] = (
        verbio_raw_predictions
    )

    results["verbio_stress_prediction"] = (
        verbio_clipped_predictions
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    results.to_csv(
        OUTPUT_PATH,
        index=False
    )

    # ---------------------------------------------------------
    # GENERATE REPORT
    # ---------------------------------------------------------

    mas_distribution = (
        results["mas_stress_prediction"]
        .value_counts()
        .to_dict()
    )

    report = []

    report.append("=" * 70)
    report.append("IEMOCAP STRESS PREDICTION REPORT")
    report.append("=" * 70)

    report.append("")
    report.append(f"Total utterances: {len(results)}")
    report.append(f"Number of audio features: {len(feature_columns)}")

    report.append("")
    report.append("MAS BINARY STRESS PREDICTIONS")
    report.append("-" * 70)

    report.append(
        f"No stress: {mas_distribution.get('no_stress', 0)}"
    )

    report.append(
        f"Stress: {mas_distribution.get('stress', 0)}"
    )

    report.append(
        f"Mean stress probability: "
        f"{stress_probabilities.mean():.4f}"
    )

    report.append(
        f"Minimum stress probability: "
        f"{stress_probabilities.min():.4f}"
    )

    report.append(
        f"Maximum stress probability: "
        f"{stress_probabilities.max():.4f}"
    )

    report.append("")
    report.append("VERBIO CONTINUOUS STRESS PREDICTIONS")
    report.append("-" * 70)

    report.append(
        f"Mean raw prediction: "
        f"{verbio_raw_predictions.mean():.4f}"
    )

    report.append(
        f"Mean clipped prediction: "
        f"{verbio_clipped_predictions.mean():.4f}"
    )

    report.append(
        f"Minimum clipped prediction: "
        f"{verbio_clipped_predictions.min():.4f}"
    )

    report.append(
        f"Maximum clipped prediction: "
        f"{verbio_clipped_predictions.max():.4f}"
    )

    report.append(
        f"Raw predictions outside [0,1]: {outside_range}"
    )

    report.append("")
    report.append("METHODOLOGICAL NOTES")
    report.append("-" * 70)

    report.append(
        "IEMOCAP does not contain direct ground-truth stress labels."
    )

    report.append(
        "Therefore, accuracy, precision, recall, F1-score, MAE "
        "and RMSE are not calculated on IEMOCAP."
    )

    report.append(
        "MAS predictions represent binary stress estimates."
    )

    report.append(
        "VerBIO predictions represent continuous stress estimates."
    )

    report.append(
        "VerBIO raw predictions are preserved, while clipped "
        "predictions are restricted to the [0,1] interval."
    )

    report.append(
        "The models were trained on 5-second windows, whereas "
        "IEMOCAP features represent complete utterances of "
        "variable duration. This temporal difference is a "
        "limitation when interpreting predictions."
    )

    report.append(
        "IEMOCAP predictions are used for exploratory analysis "
        "against emotion and VAD annotations, not as a direct "
        "stress-model accuracy evaluation."
    )

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        REPORT_PATH,
        "w",
        encoding="utf-8"
    ) as file:
        file.write("\n".join(report))

    print("\n" + "=" * 70)
    print("PREDICTION COMPLETED")
    print("=" * 70)

    print(f"Output CSV: {OUTPUT_PATH}")
    print(f"Report: {REPORT_PATH}")

    print("\nMAS prediction distribution:")
    print(mas_distribution)

    print("\nVerBIO mean stress score:")
    print(f"{verbio_clipped_predictions.mean():.4f}")

    print("\nRaw VerBIO predictions outside [0,1]:")
    print(outside_range)


if __name__ == "__main__":
    main()