
import csv
import wave
from pathlib import Path
from collections import Counter, defaultdict
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[3]

METADATA_PATH = ROOT / "data/processed/MAS/mas_audio_metadata.csv"
CLIPS_DIR = ROOT / "data/raw/MAS/clips"
REPORT_DIR = ROOT / "data/processed/MAS/reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

with open(METADATA_PATH, "r", encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

target_counts = Counter()
source_counts = Counter()
durations = []
label_counts = Counter()

valid_rows = 0
missing_rows = []

for row in rows:
    filename = Path(row["filename"]).stem + ".wav"
    audio_path = CLIPS_DIR / filename

    target_counts[row["target"]] += 1
    source_counts[row["source_video"]] += 1

    labels = [
        label.strip()
        for label in row["original_labels"].split(";")
        if label.strip()
    ]

    for label in labels:
        label_counts[label] += 1

    if not audio_path.exists():
        missing_rows.append(filename)
        continue

    try:
        with wave.open(str(audio_path), "rb") as audio:
            duration = audio.getnframes() / audio.getframerate()
            durations.append(duration)
            valid_rows += 1
    except Exception:
        missing_rows.append(filename)

print("=" * 55)
print("MAS DATASET SUMMARY")
print("=" * 55)

print(f"Total metadata rows: {len(rows)}")
print(f"Valid audio files: {valid_rows}")
print(f"Missing/unreadable files: {len(missing_rows)}")

print("\nTARGET DISTRIBUTION")
for target, count in sorted(target_counts.items()):
    percentage = count / len(rows) * 100 if rows else 0
    print(f"{target}: {count} ({percentage:.2f}%)")

print("\nORIGINAL ANNOTATION DISTRIBUTION")
for label, count in sorted(label_counts.items()):
    print(f"{label}: {count}")

print("\nAUDIO DURATION")
if durations:
    print(f"Total duration: {sum(durations) / 60:.2f} minutes")
    print(f"Average duration: {mean(durations):.2f} seconds")
    print(f"Median duration: {median(durations):.2f} seconds")
    print(f"Shortest clip: {min(durations):.2f} seconds")
    print(f"Longest clip: {max(durations):.2f} seconds")

print("\nSOURCE VIDEO DISTRIBUTION")
print(f"Unique source videos: {len(source_counts)}")

for source, count in source_counts.most_common():
    print(f"{source}: {count}")

report_path = REPORT_DIR / "dataset_summary.txt"

with open(report_path, "w", encoding="utf-8") as f:
    f.write("MAS DATASET SUMMARY\n")
    f.write("=" * 45 + "\n")
    f.write(f"Metadata rows: {len(rows)}\n")
    f.write(f"Valid audio files: {valid_rows}\n")
    f.write(f"Missing/unreadable files: {len(missing_rows)}\n")

    f.write("\nTARGET DISTRIBUTION\n")
    for target, count in sorted(target_counts.items()):
        percentage = count / len(rows) * 100 if rows else 0
        f.write(f"{target}: {count} ({percentage:.2f}%)\n")

    f.write("\nORIGINAL ANNOTATION DISTRIBUTION\n")
    for label, count in sorted(label_counts.items()):
        f.write(f"{label}: {count}\n")

    f.write("\nAUDIO DURATION\n")
    if durations:
        f.write(f"Total minutes: {sum(durations) / 60:.2f}\n")
        f.write(f"Average seconds: {mean(durations):.2f}\n")
        f.write(f"Median seconds: {median(durations):.2f}\n")
        f.write(f"Shortest seconds: {min(durations):.2f}\n")
        f.write(f"Longest seconds: {max(durations):.2f}\n")

    f.write("\nSOURCE VIDEO DISTRIBUTION\n")
    for source, count in source_counts.most_common():
        f.write(f"{source}: {count}\n")

    f.write("\nMISSING OR UNREADABLE FILES\n")
    for filename in missing_rows:
        f.write(filename + "\n")

print(f"\nReport saved to: {report_path}")
