import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    ROOT / "data" / "processed" / "IEMOCAP" /
    "iemocap_stress_predictions.csv"
)

OUTPUT_PATH = (
    ROOT / "reports" / "iemocap" / "tables" /
    "iemocap_vad_by_emotion.csv"
)


def main():
    print("=" * 70)
    print("IEMOCAP VAD VALIDATION BY EMOTION")
    print("=" * 70)

    df = pd.read_csv(INPUT_PATH)

    vad_columns = [
        "valence",
        "arousal",
        "dominance"
    ]

    required = ["emotion"] + vad_columns

    missing = [
        column for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df["emotion"] = (
        df["emotion"]
        .fillna("xxx")
        .astype(str)
        .str.lower()
        .str.strip()
    )

    for column in vad_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    print("\nOverall VAD statistics:")
    print(
        df[vad_columns].describe().to_string()
    )

    print("\nVAD statistics by emotion:")

    summary = (
        df.groupby("emotion")
        .agg(
            count=("emotion", "size"),
            valence_mean=("valence", "mean"),
            valence_median=("valence", "median"),
            arousal_mean=("arousal", "mean"),
            arousal_median=("arousal", "median"),
            dominance_mean=("dominance", "mean"),
            dominance_median=("dominance", "median")
        )
        .reset_index()
        .sort_values("count", ascending=False)
    )

    print(summary.to_string(index=False))

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    summary.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("\nSaved:", OUTPUT_PATH)

    print("\nVAD unique values and ranges:")

    for column in vad_columns:
        print(f"\n{column}")
        print("Minimum:", df[column].min())
        print("Maximum:", df[column].max())
        print("Unique values:", sorted(df[column].dropna().unique())[:20])


if __name__ == "__main__":
    main()