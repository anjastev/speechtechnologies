
import csv
import wave
from pathlib import Path
from collections import defaultdict
from statistics import mean, median

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]

METADATA_PATH = ROOT / "data/processed/MAS/mas_audio_metadata.csv"
CLIPS_DIR = ROOT / "data/raw/MAS/clips"
OUTPUT_DIR = ROOT / "data/processed/MAS/reports/phase2"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

with open(METADATA_PATH, "r", encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

durations = []
durations_by_class = defaultdict(list)

for row in rows:
    filename = Path(row["filename"]).stem + ".wav"
    audio_path = CLIPS_DIR / filename

    if not audio_path.exists():
        continue

    try:
        with wave.open(str(audio_path), "rb") as audio:
            duration = audio.getnframes() / audio.getframerate()

        target = row["target"].strip()

        durations.append(duration)
        durations_by_class[target].append(duration)

    except (wave.Error, OSError) as error:
        print(f"Could not read {filename}: {error}")

print("=" * 50)
print("MAS AUDIO DURATION ANALYSIS")
print("=" * 50)

if durations:
    print(f"Number of clips: {len(durations)}")
    print(f"Total duration: {sum(durations) / 60:.2f} minutes")
    print(f"Mean duration: {mean(durations):.2f} seconds")
    print(f"Median duration: {median(durations):.2f} seconds")
    print(f"Minimum duration: {min(durations):.2f} seconds")
    print(f"Maximum duration: {max(durations):.2f} seconds")

print("\nDURATION BY CLASS")

for target, values in sorted(durations_by_class.items()):
    print(
        f"{target}: "
        f"n={len(values)}, "
        f"mean={mean(values):.2f}s, "
        f"median={median(values):.2f}s, "
        f"min={min(values):.2f}s, "
        f"max={max(values):.2f}s"
    )

# Histogram
fig, ax = plt.subplots(figsize=(9, 5))

ax.hist(
    durations,
    bins=20,
    edgecolor="black",
    alpha=0.8
)

ax.set_title("MAS Dataset - Audio Duration Distribution")
ax.set_xlabel("Duration (seconds)")
ax.set_ylabel("Number of clips")
ax.grid(axis="y", alpha=0.3)

fig.tight_layout()

hist_path = OUTPUT_DIR / "audio_duration_distribution.png"
fig.savefig(hist_path, dpi=300)
plt.close(fig)

# Boxplot by class
class_order = ["no_stress", "stress"]
box_data = [
    durations_by_class[target]
    for target in class_order
    if durations_by_class[target]
]
box_labels = [
    target
    for target in class_order
    if durations_by_class[target]
]

fig, ax = plt.subplots(figsize=(8, 5))

ax.boxplot(box_data, tick_labels=box_labels)

ax.set_title("Audio Duration by Stress Class")
ax.set_xlabel("Class")
ax.set_ylabel("Duration (seconds)")
ax.grid(axis="y", alpha=0.3)

fig.tight_layout()

box_path = OUTPUT_DIR / "duration_by_class.png"
fig.savefig(box_path, dpi=300)
plt.close(fig)

print(f"\nHistogram saved to: {hist_path}")
print(f"Boxplot saved to: {box_path}")
