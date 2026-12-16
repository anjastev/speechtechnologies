
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]

METADATA_FILE = (
    PROJECT_ROOT / "data" / "processed" / "CREMA-D"
    / "cremad_metadata.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "CREMA-D"


def visualize_dataset():
    df = pd.read_csv(METADATA_FILE)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Emotion distribution
    emotion_counts = df["emotion"].value_counts().sort_index()

    plt.figure(figsize=(10, 6))
    emotion_counts.plot(kind="bar")

    plt.title("CREMA-D Emotion Distribution")
    plt.xlabel("Emotion")
    plt.ylabel("Number of recordings")
    plt.xticks(rotation=45)
    plt.tight_layout()

    emotion_plot = OUTPUT_DIR / "emotion_distribution.png"
    plt.savefig(emotion_plot)
    plt.show()

    print("Saved:", emotion_plot)

    # Actor distribution
    actor_counts = df["actor_id"].value_counts().sort_index()

    plt.figure(figsize=(12, 6))
    actor_counts.plot(kind="bar")

    plt.title("CREMA-D Recordings per Actor")
    plt.xlabel("Actor ID")
    plt.ylabel("Number of recordings")
    plt.tight_layout()

    actor_plot = OUTPUT_DIR / "actor_distribution.png"
    plt.savefig(actor_plot)
    plt.show()

    print("Saved:", actor_plot)


if __name__ == "__main__":
    visualize_dataset()
