
import json
import wave
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

ANNOTATIONS_PATH = ROOT / "data/raw/MAS/annotations.json"
CLIPS_DIR = ROOT / "data/raw/MAS/clips"
METADATA_PATH = ROOT / "data/processed/MAS/mas_audio_metadata.csv"
REPORT_DIR = ROOT / "data/processed/MAS/reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

with open(ANNOTATIONS_PATH, "r", encoding="utf-8") as f:
    annotations = json.load(f)

with open(METADATA_PATH, "r", encoding="utf-8-sig", newline="") as f:
    metadata = list(csv.DictReader(f))

expected_files = {
    Path(filename).stem + ".wav"
    for filename in annotations
}

metadata_files = {
    Path(row["filename"]).stem + ".wav"
    for row in metadata
}

actual_files = {
    path.name
    for path in CLIPS_DIR.glob("*.wav")
}

print("=" * 55)
print("MAS AUDIO FILE VALIDATION")
print("=" * 55)

print(f"Expected from annotations: {len(expected_files)}")
print(f"Files in clips folder:     {len(actual_files)}")
print(f"Rows in metadata CSV:      {len(metadata)}")

missing_files = sorted(expected_files - actual_files)
extra_files = sorted(actual_files - expected_files)

print(f"\nMissing WAV files: {len(missing_files)}")
print(f"Extra WAV files:   {len(extra_files)}")

valid_files = []
invalid_files = []

for filename in sorted(actual_files):
    path = CLIPS_DIR / filename

    try:
        with wave.open(str(path), "rb") as audio:
            channels = audio.getnchannels()
            sample_rate = audio.getframerate()
            sample_width = audio.getsampwidth()
            frames = audio.getnframes()
            duration = frames / sample_rate if sample_rate else 0

            problems = []

            if channels != 1:
                problems.append(f"channels={channels}")

            if sample_rate != 16000:
                problems.append(f"sample_rate={sample_rate}")

            if sample_width != 2:
                problems.append(f"sample_width={sample_width}")

            if frames == 0:
                problems.append("empty audio")

            if problems:
                invalid_files.append((filename, ", ".join(problems)))
            else:
                valid_files.append((filename, duration))

    except Exception as error:
        invalid_files.append((filename, str(error)))

print(f"\nValid WAV files:   {len(valid_files)}")
print(f"Invalid WAV files: {len(invalid_files)}")

if missing_files:
    print("\nMISSING FILES:")
    for filename in missing_files:
        print(filename)

if extra_files:
    print("\nEXTRA FILES:")
    for filename in extra_files:
        print(filename)

if invalid_files:
    print("\nINVALID FILES:")
    for filename, reason in invalid_files:
        print(f"{filename}: {reason}")

report_path = REPORT_DIR / "audio_validation_report.txt"

with open(report_path, "w", encoding="utf-8") as f:
    f.write("MAS AUDIO VALIDATION REPORT\n")
    f.write("=" * 45 + "\n")
    f.write(f"Expected files: {len(expected_files)}\n")
    f.write(f"Actual files: {len(actual_files)}\n")
    f.write(f"Valid files: {len(valid_files)}\n")
    f.write(f"Invalid files: {len(invalid_files)}\n")
    f.write(f"Missing files: {len(missing_files)}\n")
    f.write(f"Extra files: {len(extra_files)}\n")

    f.write("\nMISSING FILES\n")
    for filename in missing_files:
        f.write(filename + "\n")

    f.write("\nINVALID FILES\n")
    for filename, reason in invalid_files:
        f.write(f"{filename}: {reason}\n")

print(f"\nReport saved to: {report_path}")
