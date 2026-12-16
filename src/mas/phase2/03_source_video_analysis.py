
import csv
from pathlib import Path
from collections import Counter, defaultdict

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]

METADATA_PATH = ROOT / "data/processed/MAS/mas_audio_metadata.csv"
OUTPUT_DIR = ROOT / "data/processed/MAS/reports/phase2"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

with open(METADATA_PATH, "r", encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

source_counts = Counter()
source_classes = defaultdict(Counter)

for row in rows:
    source = row["source_video"].strip()
    target = row["target"].strip()

    source_counts[source] += 1
    source_classes[source][target] += 1

print("=" * 55)
print("MAS SOURCE VIDEO ANALYSIS")
print("=" * 55)

print(f"Total clips: {len(rows)}")
print(f"Unique source videos: {len(source_counts)}")
print(f"Average clips per source: {len(rows) / len(source_counts):.2f}")

print("\nTOP 20 SOURCES BY NUMBER OF CLIPS")

for source, count in source_counts.most_common(20):
    print(f"{source}: {count}")

# Save complete source statistics
csv_path = OUTPUT_DIR / "source_video_statistics.csv"

with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
    writer = csv.writer(f)

    writer.writerow([
        "source_video",
        "total_clips",
        "no_stress",
        "stress"
    ])

    for source, count in source_counts.most_common():
        writer.writerow([
            source,
            count,
            source_classes[source]["no_stress"],
            source_classes[source]["stress"]
        ])

# Plot top 20 sources
top_sources = source_counts.most_common(20)

names = [item[0] for item in top_sources]
counts = [item[1] for item in top_sources]

fig, ax = plt.subplots(figsize=(12, 8))

ax.barh(names[::-1], counts[::-1])

ax.set_title("Top 20 MAS Source Videos by Number of Clips")
ax.set_xlabel("Number of clips")
ax.set_ylabel("Source video")
ax.grid(axis="x", alpha=0.3)

fig.tight_layout()

chart_path = OUTPUT_DIR / "clips_per_source_video.png"
fig.savefig(chart_path, dpi=300)
plt.close(fig)

print(f"\nStatistics saved to: {csv_path}")
print(f"Chart saved to: {chart_path}")
