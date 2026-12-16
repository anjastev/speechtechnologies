
import csv
import wave
from pathlib import Path
from collections import Counter
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[3]

METADATA_PATH = ROOT / "data/processed/MAS/mas_audio_metadata.csv"
CLIPS_DIR = ROOT / "data/raw/MAS/clips"
OUTPUT_DIR = ROOT / "data/processed/MAS/reports/phase2"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

with open(METADATA_PATH, "r", encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

targets = Counter()
sources = Counter()
durations = []
annotations = Counter()

for row in rows:
    target = row["target"].strip()
    source = row["source_video"].strip()

    targets[target] += 1
    sources[source] += 1

    for label in row["original_labels"].split(";"):
        label = label.strip()
        if label:
            annotations[label] += 1

    filename = Path(row["filename"]).stem + ".wav"
    audio_path = CLIPS_DIR / filename

    if audio_path.exists():
        try:
            with wave.open(str(audio_path), "rb") as audio:
                duration = audio.getnframes() / audio.getframerate()
                durations.append(duration)
        except (wave.Error, OSError):
            pass

total = len(rows)
report_path = OUTPUT_DIR / "phase2_summary.txt"

with open(report_path, "w", encoding="utf-8") as f:
    f.write("MAS DATASET - PHASE 2 SUMMARY\n")
    f.write("=" * 55 + "\n\n")

    f.write("GENERAL INFORMATION\n")
    f.write(f"Total metadata records: {total}\n")
    f.write(f"Unique source videos: {len(sources)}\n")
    f.write(f"Audio files measured: {len(durations)}\n\n")

    f.write("CLASS DISTRIBUTION\n")
    for target, count in sorted(targets.items()):
        percentage = count / total * 100 if total else 0
        f.write(f"{target}: {count} ({percentage:.2f}%)\n")

    f.write("\nORIGINAL ANNOTATIONS\n")
    for label, count in sorted(annotations.items()):
        f.write(f"{label}: {count}\n")

    f.write("\nAUDIO DURATION\n")
    if durations:
        f.write(f"Total minutes: {sum(durations) / 60:.2f}\n")
        f.write(f"Mean duration: {mean(durations):.2f} seconds\n")
        f.write(f"Median duration: {median(durations):.2f} seconds\n")
        f.write(f"Minimum duration: {min(durations):.2f} seconds\n")
        f.write(f"Maximum duration: {max(durations):.2f} seconds\n")

    f.write("\nTOP 20 SOURCE VIDEOS\n")
    for source, count in sources.most_common(20):
        f.write(f"{source}: {count}\n")

print(f"Phase 2 summary saved to: {report_path}")
