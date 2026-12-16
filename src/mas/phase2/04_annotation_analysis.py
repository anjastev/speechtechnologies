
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

annotation_counts = Counter()
combination_counts = Counter()

for row in rows:
    raw_labels = row["original_labels"].strip()

    labels = tuple(sorted(
        label.strip()
        for label in raw_labels.split(";")
        if label.strip()
    ))

    for label in labels:
        annotation_counts[label] += 1

    combination_counts[labels] += 1

print("=" * 55)
print("MAS ORIGINAL ANNOTATION ANALYSIS")
print("=" * 55)

print(f"Total clips: {len(rows)}")

print("\nANNOTATION COUNTS")
for label, count in annotation_counts.most_common():
    percentage = count / len(rows) * 100 if rows else 0
    print(f"{label}: {count} ({percentage:.2f}%)")

print("\nANNOTATION COMBINATIONS")
for combination, count in combination_counts.most_common():
    print(f"{' + '.join(combination)}: {count}")

# Plot annotation occurrences
labels = list(annotation_counts.keys())
counts = list(annotation_counts.values())

fig, ax = plt.subplots(figsize=(9, 5))

bars = ax.bar(labels, counts)

ax.set_title("MAS Original Annotation Distribution")
ax.set_xlabel("Annotation")
ax.set_ylabel("Number of clips")
ax.tick_params(axis="x", rotation=20)
ax.grid(axis="y", alpha=0.3)

for bar, count in zip(bars, counts):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 1,
        str(count),
        ha="center",
        va="bottom"
    )

fig.tight_layout()

chart_path = OUTPUT_DIR / "annotation_distribution.png"
fig.savefig(chart_path, dpi=300)
plt.close(fig)

# Save combinations
report_path = OUTPUT_DIR / "annotation_combinations.txt"

with open(report_path, "w", encoding="utf-8") as f:
    f.write("MAS ANNOTATION COMBINATIONS\n")
    f.write("=" * 45 + "\n")

    for combination, count in combination_counts.most_common():
        f.write(f"{' + '.join(combination)}: {count}\n")

print(f"\nChart saved to: {chart_path}")
print(f"Combinations saved to: {report_path}")
