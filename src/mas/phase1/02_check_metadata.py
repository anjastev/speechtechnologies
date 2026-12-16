
import json
import csv
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[3]

ANNOTATIONS_PATH = ROOT / "data/raw/MAS/annotations.json"
METADATA_PATH = ROOT / "data/processed/MAS/mas_audio_metadata.csv"
CLIPS_DIR = ROOT / "data/raw/MAS/clips"
REPORT_DIR = ROOT / "data/processed/MAS/reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

with open(ANNOTATIONS_PATH, "r", encoding="utf-8") as f:
    annotations = json.load(f)

with open(METADATA_PATH, "r", encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))


def expected_target(labels):
    if "no stress" in labels:
        return "no_stress"

    if "audio stress" in labels or "prosodic stress" in labels:
        return "stress"

    return "review"


errors = []
seen = Counter()
targets = Counter()

for row_number, row in enumerate(rows, start=2):
    filename = row.get("filename", "").strip()

    if not filename:
        errors.append(f"Row {row_number}: missing filename")
        continue

    stem = Path(filename).stem
    wav_filename = stem + ".wav"
    json_filename = stem + ".mp4"

    seen[stem] += 1

    if json_filename not in annotations:
        errors.append(f"{json_filename}: not found in annotations.json")
        continue

    original_labels = annotations[json_filename]
    expected = expected_target(original_labels)
    actual = row.get("target", "").strip()

    if actual != expected:
        errors.append(
            f"{wav_filename}: target={actual}, expected={expected}"
        )

    if not (CLIPS_DIR / wav_filename).exists():
        errors.append(f"{wav_filename}: WAV file does not exist")

    targets[actual] += 1


duplicates = [
    filename for filename, count in seen.items()
    if count > 1
]

metadata_stems = set(seen)
annotation_stems = {
    Path(filename).stem for filename in annotations
}
audio_stems = {
    path.stem for path in CLIPS_DIR.glob("*.wav")
}

print("=" * 55)
print("MAS METADATA VALIDATION")
print("=" * 55)

print(f"Metadata rows: {len(rows)}")
print(f"Unique metadata files: {len(metadata_stems)}")
print(f"Duplicate records: {len(duplicates)}")
print(f"Metadata files without WAV: {len(metadata_stems - audio_stems)}")
print(f"WAV files without metadata: {len(audio_stems - metadata_stems)}")

print("\nTARGET DISTRIBUTION")

for target, count in sorted(targets.items()):
    percentage = count / len(rows) * 100 if rows else 0
    print(f"{target}: {count} ({percentage:.2f}%)")

print(f"\nValidation errors: {len(errors)}")

if duplicates:
    print("\nDUPLICATES:")
    for filename in duplicates:
        print(filename)

if errors:
    print("\nERRORS:")
    for error in errors:
        print(error)

report_path = REPORT_DIR / "metadata_validation_report.txt"

with open(report_path, "w", encoding="utf-8") as f:
    f.write("MAS METADATA VALIDATION REPORT\n")
    f.write("=" * 45 + "\n")
    f.write(f"Metadata rows: {len(rows)}\n")
    f.write(f"Unique files: {len(metadata_stems)}\n")
    f.write(f"Duplicate records: {len(duplicates)}\n")
    f.write(f"Validation errors: {len(errors)}\n")

    f.write("\nTARGET DISTRIBUTION\n")
    for target, count in sorted(targets.items()):
        percentage = count / len(rows) * 100 if rows else 0
        f.write(f"{target}: {count} ({percentage:.2f}%)\n")

    f.write("\nERRORS\n")
    for error in errors:
        f.write(error + "\n")

print(f"\nReport saved to: {report_path}")
