import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from scipy.stats import spearmanr, kruskal


ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    ROOT / "data" / "processed" / "IEMOCAP" /
    "iemocap_stress_predictions.csv"
)

REPORT_DIR = ROOT / "reports" / "iemocap"
FIGURE_DIR = REPORT_DIR / "figures"
TABLE_DIR = REPORT_DIR / "tables"

MIN_GROUP_SIZE = 30

STRESS_PROBABILITY = "mas_stress_probability"
VERBIO_SCORE = "verbio_stress_prediction"

VAD_COLUMNS = [
    "valence",
    "arousal",
    "dominance"
]


def save_table(df, filename):
    path = TABLE_DIR / filename
    df.to_csv(path, index=False)
    print(f"Saved: {path}")


def calculate_spearman(df, prediction_column, vad_column):
    data = df[
        [prediction_column, vad_column]
    ].dropna()

    if len(data) < 3:
        return {
            "prediction": prediction_column,
            "vad_variable": vad_column,
            "n": len(data),
            "spearman_r": np.nan,
            "p_value": np.nan
        }

    correlation, p_value = spearmanr(
        data[prediction_column],
        data[vad_column]
    )

    return {
        "prediction": prediction_column,
        "vad_variable": vad_column,
        "n": len(data),
        "spearman_r": correlation,
        "p_value": p_value
    }


def main():
    print("=" * 70)
    print("IEMOCAP STRESS PREDICTION ANALYSIS")
    print("=" * 70)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------
    # 1. LOAD DATA
    # ---------------------------------------------------------

    print("\n[1/6] Loading predictions...")

    df = pd.read_csv(INPUT_PATH)

    print(f"Total utterances: {len(df)}")

    required_columns = [
        "emotion",
        STRESS_PROBABILITY,
        VERBIO_SCORE,
        *VAD_COLUMNS
    ]

    missing = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    df["emotion"] = (
        df["emotion"]
        .fillna("xxx")
        .astype(str)
        .str.lower()
        .str.strip()
    )

    df[STRESS_PROBABILITY] = pd.to_numeric(
        df[STRESS_PROBABILITY],
        errors="coerce"
    )

    df[VERBIO_SCORE] = pd.to_numeric(
        df[VERBIO_SCORE],
        errors="coerce"
    )

    for column in VAD_COLUMNS:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    # ---------------------------------------------------------
    # 2. PREDICTION DISTRIBUTIONS
    # ---------------------------------------------------------

    print("\n[2/6] Analyzing prediction distributions...")

    mas_distribution = (
        df["mas_stress_prediction"]
        .value_counts()
        .rename_axis("prediction")
        .reset_index(name="count")
    )

    mas_distribution["percentage"] = (
        mas_distribution["count"] / len(df) * 100
    )

    verbio_summary = pd.DataFrame([{
        "count": df[VERBIO_SCORE].count(),
        "mean": df[VERBIO_SCORE].mean(),
        "std": df[VERBIO_SCORE].std(),
        "median": df[VERBIO_SCORE].median(),
        "min": df[VERBIO_SCORE].min(),
        "max": df[VERBIO_SCORE].max()
    }])

    emotion_distribution = (
        df["emotion"]
        .value_counts()
        .rename_axis("emotion")
        .reset_index(name="count")
    )

    emotion_distribution["percentage"] = (
        emotion_distribution["count"] / len(df) * 100
    )

    save_table(
        mas_distribution,
        "iemocap_mas_prediction_distribution.csv"
    )

    save_table(
        verbio_summary,
        "iemocap_verbio_prediction_summary.csv"
    )

    save_table(
        emotion_distribution,
        "iemocap_emotion_distribution.csv"
    )

    # ---------------------------------------------------------
    # 3. EMOTION GROUP ANALYSIS
    # ---------------------------------------------------------

    print("\n[3/6] Analyzing predictions by emotion...")

    known_emotions = df[df["emotion"] != "xxx"].copy()

    emotion_counts = known_emotions["emotion"].value_counts()

    valid_emotions = emotion_counts[
        emotion_counts >= MIN_GROUP_SIZE
    ].index.tolist()

    emotion_data = known_emotions[
        known_emotions["emotion"].isin(valid_emotions)
    ].copy()

    emotion_summary = (
        emotion_data
        .groupby("emotion")
        .agg(
            count=(STRESS_PROBABILITY, "count"),
            mas_probability_mean=(STRESS_PROBABILITY, "mean"),
            mas_probability_median=(STRESS_PROBABILITY, "median"),
            verbio_mean=(VERBIO_SCORE, "mean"),
            verbio_median=(VERBIO_SCORE, "median"),
            valence_mean=("valence", "mean"),
            arousal_mean=("arousal", "mean"),
            dominance_mean=("dominance", "mean")
        )
        .reset_index()
    )

    save_table(
        emotion_summary,
        "iemocap_stress_by_emotion.csv"
    )

    excluded_emotions = emotion_counts[
        emotion_counts < MIN_GROUP_SIZE
    ]

    # ---------------------------------------------------------
    # 4. SPEARMAN CORRELATIONS WITH VAD
    # ---------------------------------------------------------

    print("\n[4/6] Calculating Spearman correlations...")

    correlation_results = []

    prediction_columns = [
        STRESS_PROBABILITY,
        VERBIO_SCORE
    ]

    for prediction_column in prediction_columns:
        for vad_column in VAD_COLUMNS:
            result = calculate_spearman(
                df,
                prediction_column,
                vad_column
            )

            correlation_results.append(result)

    correlation_df = pd.DataFrame(
        correlation_results
    )

    save_table(
        correlation_df,
        "iemocap_stress_vad_correlations.csv"
    )

    # ---------------------------------------------------------
    # 5. KRUSKAL-WALLIS TESTS
    # ---------------------------------------------------------

    print("\n[5/6] Running Kruskal-Wallis tests...")

    kruskal_results = []

    for prediction_column in prediction_columns:

        groups = []

        for emotion in valid_emotions:
            values = emotion_data.loc[
                emotion_data["emotion"] == emotion,
                prediction_column
            ].dropna()

            if len(values) > 0:
                groups.append(values)

        if len(groups) >= 2:
            statistic, p_value = kruskal(*groups)

            kruskal_results.append({
                "prediction": prediction_column,
                "number_of_emotion_groups": len(groups),
                "statistic": statistic,
                "p_value": p_value
            })

    kruskal_df = pd.DataFrame(kruskal_results)

    save_table(
        kruskal_df,
        "iemocap_emotion_kruskal_tests.csv"
    )

    # ---------------------------------------------------------
    # 6. VISUALIZATIONS
    # ---------------------------------------------------------

    print("\n[6/6] Creating visualizations...")

    # MAS prediction distribution
    plt.figure(figsize=(8, 5))

    sns.barplot(
        data=mas_distribution,
        x="prediction",
        y="count"
    )

    plt.title("MAS Binary Stress Prediction Distribution")
    plt.xlabel("Predicted class")
    plt.ylabel("Number of utterances")
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "mas_stress_prediction_distribution.png",
        dpi=300
    )

    plt.close()

    # VerBIO score distribution
    plt.figure(figsize=(9, 5))

    sns.histplot(
        df[VERBIO_SCORE].dropna(),
        bins=30,
        kde=True
    )

    plt.title("VerBIO Continuous Stress Prediction Distribution")
    plt.xlabel("Predicted stress score")
    plt.ylabel("Number of utterances")
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "verbio_stress_prediction_distribution.png",
        dpi=300
    )

    plt.close()

    # Stress probability by emotion
    if not emotion_data.empty:
        plt.figure(figsize=(11, 6))

        sns.boxplot(
            data=emotion_data,
            x="emotion",
            y=STRESS_PROBABILITY
        )

        plt.title("MAS Stress Probability by Emotion")
        plt.xlabel("Emotion")
        plt.ylabel("Predicted stress probability")
        plt.tight_layout()

        plt.savefig(
            FIGURE_DIR / "mas_stress_probability_by_emotion.png",
            dpi=300
        )

        plt.close()

        # VerBIO score by emotion
        plt.figure(figsize=(11, 6))

        sns.boxplot(
            data=emotion_data,
            x="emotion",
            y=VERBIO_SCORE
        )

        plt.title("VerBIO Stress Score by Emotion")
        plt.xlabel("Emotion")
        plt.ylabel("Predicted stress score")
        plt.tight_layout()

        plt.savefig(
            FIGURE_DIR / "verbio_stress_by_emotion.png",
            dpi=300
        )

        plt.close()

    # Correlation heatmap
    heatmap_data = correlation_df.pivot(
        index="prediction",
        columns="vad_variable",
        values="spearman_r"
    )

    plt.figure(figsize=(9, 4))

    sns.heatmap(
        heatmap_data,
        annot=True,
        fmt=".3f",
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1
    )

    plt.title("Spearman Correlation: Stress Predictions and VAD")
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "stress_vad_correlation_heatmap.png",
        dpi=300
    )

    plt.close()

    # ---------------------------------------------------------
    # TEXT REPORT
    # ---------------------------------------------------------

    report = []

    report.append("=" * 70)
    report.append("IEMOCAP STRESS PREDICTION ANALYSIS REPORT")
    report.append("=" * 70)

    report.append("")
    report.append(f"Total utterances: {len(df)}")
    report.append(
        f"Known emotion annotations: {len(known_emotions)}"
    )
    report.append(
        f"Unknown emotion annotations (xxx): "
        f"{(df['emotion'] == 'xxx').sum()}"
    )

    report.append("")
    report.append("MAS BINARY PREDICTION DISTRIBUTION")
    report.append("-" * 70)
    report.append(mas_distribution.to_string(index=False))

    report.append("")
    report.append("VERBIO CONTINUOUS PREDICTION SUMMARY")
    report.append("-" * 70)
    report.append(verbio_summary.to_string(index=False))

    report.append("")
    report.append("PREDICTIONS BY EMOTION")
    report.append("-" * 70)
    report.append(emotion_summary.to_string(index=False))

    report.append("")
    report.append("EMOTIONS EXCLUDED FROM GROUP TESTS")
    report.append("-" * 70)

    if len(excluded_emotions) > 0:
        report.append(excluded_emotions.to_string())
    else:
        report.append("None")

    report.append("")
    report.append("SPEARMAN CORRELATIONS WITH VAD")
    report.append("-" * 70)
    report.append(correlation_df.to_string(index=False))

    report.append("")
    report.append("KRUSKAL-WALLIS TESTS")
    report.append("-" * 70)

    if not kruskal_df.empty:
        report.append(kruskal_df.to_string(index=False))
    else:
        report.append(
            "Not enough valid emotion groups for statistical testing."
        )

    report.append("")
    report.append("METHODOLOGICAL LIMITATIONS")
    report.append("-" * 70)

    report.append(
        "IEMOCAP does not provide direct ground-truth stress labels."
    )

    report.append(
        "The analyses describe associations between model predictions, "
        "emotion annotations and VAD values."
    )

    report.append(
        "The Kruskal-Wallis test evaluates differences in prediction "
        "distributions across emotion groups. It does not establish "
        "that emotion causes stress."
    )

    report.append(
        "The xxx category represents unspecified emotion annotation "
        "and is excluded from emotion-group comparisons."
    )

    report.append(
        "Emotion categories with fewer than 30 utterances are excluded "
        "from the Kruskal-Wallis tests and emotion boxplots."
    )

    report.append(
        "No accuracy, precision, recall, F1-score, MAE or RMSE is "
        "calculated because IEMOCAP has no direct stress ground truth."
    )

    report.append(
        "The models were trained using 5-second windows, whereas "
        "IEMOCAP features represent complete utterances of variable "
        "duration. This temporal difference must be considered when "
        "interpreting the results."
    )

    with open(
        REPORT_DIR / "iemocap_stress_prediction_analysis.txt",
        "w",
        encoding="utf-8"
    ) as file:
        file.write("\n".join(report))

    print("\n" + "=" * 70)
    print("IEMOCAP ANALYSIS COMPLETED")
    print("=" * 70)

    print("\nEmotion groups included:")
    print(valid_emotions)

    print("\nSpearman correlations:")
    print(correlation_df.to_string(index=False))

    print("\nKruskal-Wallis tests:")
    print(kruskal_df.to_string(index=False))

    print("\nReports:")
    print(REPORT_DIR)

    print("\nFigures:")
    print(FIGURE_DIR)


if __name__ == "__main__":
    main()