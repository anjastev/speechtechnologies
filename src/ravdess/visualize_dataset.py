
import pandas as pd
import matplotlib.pyplot as plt

from config import METADATA_PATH, PROCESSED_DIR


def main():

    df = pd.read_csv(METADATA_PATH)

    emotion_counts = df["emotion"].value_counts().sort_index()

    emotion_counts.plot(
        kind="bar",
        figsize=(10, 6)
    )

    plt.title("RAVDESS Emotion Distribution")
    plt.xlabel("Emotion")
    plt.ylabel("Number of recordings")
    plt.xticks(rotation=30)

    plt.tight_layout()

    output = PROCESSED_DIR / "emotion_distribution.png"

    plt.savefig(output, dpi=150)

    plt.show()

    print("Chart saved:", output)


if __name__ == "__main__":
    main()
