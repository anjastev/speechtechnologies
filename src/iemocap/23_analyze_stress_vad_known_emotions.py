import pandas as pd
from scipy.stats import spearmanr
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    ROOT / "data" / "processed" / "IEMOCAP" /
    "iemocap_stress_predictions.csv"
)

OUTPUT_PATH = (
    ROOT / "reports" / "iemocap" / "tables" /
    "iemocap_stress_vad_known_emotions.csv"
)

PREDICTIONS = [
    "mas_stress_probability",
    "verbio_stress_prediction"
]

VAD_COLUMNS = [
    "valence",
    "arousal",
    "dominance"
]

MIN_GROUP_SIZE = 30


def calculate_correlation(data, prediction, vad):
    subset = data[[prediction, vad]].dropna()

    if len(subset) < 3:
        return None

    rho, p_value = spearmanr(
        subset[prediction],
        subset[vad]
    )

    return {
        "emotion": "all",
        "prediction": prediction,
        "vad_variable": vad,
        "n": len(subset),
        "spearman_r": rho,
        "p_value": p_value
    }


def main():
    print("=" * 70)
    print("STRESS-VAD ANALYSIS: KNOWN EMOTIONS")
    print("=" * 70)

    df = pd.read_csv(INPUT_PATH)

    df["emotion"] = (
        df["emotion"]
        .fillna("xxx")
        .astype(str)
        .str.lower()
        .str.strip()
    )

    for column in PREDICTIONS + VAD_COLUMNS:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    known = df[df["emotion"] != "xxx"].copy()

    print("\nTotal utterances:", len(df))
    print("Known emotion utterances:", len(known))
    print("Unknown emotion utterances:", len(df) - len(known))

    results = []

    # All utterances
    for prediction in PREDICTIONS:
        for vad in VAD_COLUMNS:
            result = calculate_correlation(
                df,
                prediction,
                vad
            )

            if result:
                result["emotion"] = "all_utterances"
                results.append(result)

    # Known emotions only
    for prediction in PREDICTIONS:
        for vad in VAD_COLUMNS:
            result = calculate_correlation(
                known,
                prediction,
                vad
            )

            if result:
                result["emotion"] = "known_emotions_only"
                results.append(result)

    # Individual emotion groups
    emotion_counts = known["emotion"].value_counts()

    valid_emotions = emotion_counts[
        emotion_counts >= MIN_GROUP_SIZE
    ].index.tolist()

    for emotion in valid_emotions:
        group = known[known["emotion"] == emotion]

        for prediction in PREDICTIONS:
            for vad in VAD_COLUMNS:
                result = calculate_correlation(
                    group,
                    prediction,
                    vad
                )

                if result:
                    result["emotion"] = emotion
                    results.append(result)

    result_df = pd.DataFrame(results)

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    result_df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("\nCorrelation results:")
    print(
        result_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print("\nSaved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()