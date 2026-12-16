
import csv
from pathlib import Path
from collections import Counter

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]

METADATA_PATH = ROOT / "data/processed/MAS/mas_audio_metadata.csv"
OUTPUT_DIR = ROOT / "data/processed/MAS/reports/phase2"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

with open(METADATA_PATH, "r", encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

targets = Counter(row["target"].strip() for row in rows)

labels = ["no_stress", "stress"]
counts = [targets.get(label, 0) for label in labels]
total = sum(counts)
percentages = [
    count / total * 100 if total else 0
    for count in counts
]

print("=" * 50)
print("MAS CLASS DISTRIBUTION")
print("=" * 50)

for label, count, percentage in zip(labels, counts, percentages):
    print(f"{label}: {count} ({percentage:.2f}%)")

fig, ax = plt.subplots(figsize=(8, 5))

bars = ax.bar(
    ["No Stress", "Stress"],
    counts,
    width=0.55
)

ax.set_title("MAS Dataset - Class Distribution")
ax.set_xlabel("Class")
ax.set_ylabel("Number of audio clips")
ax.set_ylim(0, max(counts) * 1.2 if counts else 1)

for bar, count, percentage in zip(bars, counts, percentages):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 3,
        f"{count}\n({percentage:.1f}%)",
        ha="center",
        va="bottom"
    )

ax.grid(axis="y", alpha=0.3)
fig.tight_layout()

output_path = OUTPUT_DIR / "class_distribution.png"
fig.savefig(output_path, dpi=300)
plt.close(fig)

print(f"\nChart saved to: {output_path}")
