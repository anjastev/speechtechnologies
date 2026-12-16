
from pathlib import Path
from collections import Counter
import re
import csv
import wave

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_ROOT = PROJECT_ROOT / "data" / "raw" / "IEMOCAP"
REPORT_DIR = PROJECT_ROOT / "reports" / "iemocap"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

ANNOTATION_PATTERN = re.compile(
    r"^\s*\[\s*([\d.]+)\s*-\s*([\d.]+)\s*\]\s+"
    r"(\S+)\s+(\S+)\s+"
    r"\[\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*\]"
)

DURATION_TOLERANCE = 0.25


def get_wav_metadata(path):
    try:
        with wave.open(str(path), "rb") as wav:
            frames = wav.getnframes()
            sample_rate = wav.getframerate()

            return {
                "duration": frames / sample_rate if sample_rate else 0,
                "sample_rate": sample_rate,
                "channels": wav.getnchannels(),
                "sample_width": wav.getsampwidth()
            }
    except Exception:
        return None


def main():

    print("=" * 70)
    print("IEMOCAP UTTERANCE - AUDIO MATCHING")
    print("=" * 70)

    # Index all real WAV files by filename stem.
    wav_index = {}

    wav_files = [
        p for p in DATASET_ROOT.rglob("*.wav")
        if p.is_file() and not p.name.startswith("._")
    ]

    print(f"Real WAV files found: {len(wav_files)}")
    print("Indexing WAV files...")

    for index, path in enumerate(wav_files, start=1):
        wav_index.setdefault(path.stem, []).append(path)

        if index % 1000 == 0:
            print(f"Indexed {index}/{len(wav_files)} WAV files...")

    evaluation_files = sorted(
        p for p in DATASET_ROOT.rglob("EmoEvaluation/*.txt")
        if p.is_file() and not p.name.startswith("._")
    )

    print(f"\nEvaluation files: {len(evaluation_files)}")
    print("Matching annotated utterances...")

    records = []
    missing_audio = []
    duplicate_audio = []
    invalid_audio = []
    duration_mismatches = []

    for file_index, annotation_path in enumerate(
        evaluation_files, start=1
    ):

        session = next(
            (
                f"Session{i}"
                for i in range(1, 6)
                if f"Session{i}" in annotation_path.parts
            ),
            "Unknown"
        )

        for line in annotation_path.read_text(
            encoding="utf-8",
            errors="replace"
        ).splitlines():

            match = ANNOTATION_PATTERN.match(line)

            if not match:
                continue

            start, end, turn_id, emotion, valence, arousal, dominance = (
                match.groups()
            )

            start = float(start)
            end = float(end)
            expected_duration = end - start

            candidates = wav_index.get(turn_id, [])

            if not candidates:
                missing_audio.append(turn_id)
                continue

            if len(candidates) > 1:
                duplicate_audio.append(turn_id)

            # Use the first candidate for inspection, but record duplicates.
            audio_path = candidates[0]
            metadata = get_wav_metadata(audio_path)

            if metadata is None:
                invalid_audio.append(str(audio_path))
                continue

            actual_duration = metadata["duration"]
            difference = actual_duration - expected_duration

            record = {
                "session": session,
                "dialog": annotation_path.stem,
                "turn_id": turn_id,
                "emotion": emotion.lower(),
                "start": start,
                "end": end,
                "expected_duration": expected_duration,
                "audio_path": str(audio_path),
                "actual_duration": actual_duration,
                "duration_difference": difference,
                "sample_rate": metadata["sample_rate"],
                "channels": metadata["channels"],
                "sample_width": metadata["sample_width"],
                "duration_match": (
                    abs(difference) <= DURATION_TOLERANCE
                )
            }

            records.append(record)

            if not record["duration_match"]:
                duration_mismatches.append(record)

        if file_index % 25 == 0:
            print(
                f"Processed {file_index}/{len(evaluation_files)} "
                "annotation files..."
            )

    matched_count = len(records)
    total_annotated = (
        matched_count + len(missing_audio) + len(invalid_audio)
    )

    # --------------------------------------------------
    # SUMMARY
    # --------------------------------------------------

    print("\n" + "=" * 70)
    print("MATCHING RESULTS")
    print("=" * 70)

    print(f"Annotated utterances processed: {total_annotated}")
    print(f"Matched audio segments: {matched_count}")
    print(f"Missing audio: {len(missing_audio)}")
    print(f"Invalid audio: {len(invalid_audio)}")
    print(f"Duplicate audio matches: {len(duplicate_audio)}")

    matching_durations = sum(
        1 for r in records if r["duration_match"]
    )

    print(
        f"Duration matches (tolerance {DURATION_TOLERANCE}s): "
        f"{matching_durations}"
    )
    print(f"Duration mismatches: {len(duration_mismatches)}")

    # --------------------------------------------------
    # SESSION SUMMARY
    # --------------------------------------------------

    print("\n1. MATCHES BY SESSION")
    print("-" * 70)

    session_counts = Counter(r["session"] for r in records)

    for session in sorted(session_counts):
        print(f"{session}: {session_counts[session]} matched")

    # --------------------------------------------------
    # AUDIO FORMAT SUMMARY
    # --------------------------------------------------

    print("\n2. AUDIO FORMAT DISTRIBUTION")
    print("-" * 70)

    format_counts = Counter(
        (r["sample_rate"], r["channels"], r["sample_width"])
        for r in records
    )

    for audio_format, count in format_counts.most_common():
        print(
            f"Sample rate: {audio_format[0]}, "
            f"channels: {audio_format[1]}, "
            f"sample width: {audio_format[2]} bytes: {count}"
        )

    # --------------------------------------------------
    # DURATION DIFFERENCES
    # --------------------------------------------------

    print("\n3. DURATION DIFFERENCE EXAMPLES")
    print("-" * 70)

    for record in duration_mismatches[:15]:
        print(
            f"{record['turn_id']}: "
            f"annotated={record['expected_duration']:.3f}s, "
            f"audio={record['actual_duration']:.3f}s, "
            f"difference={record['duration_difference']:+.3f}s"
        )

    # --------------------------------------------------
    # CSV OUTPUT
    # --------------------------------------------------

    csv_path = REPORT_DIR / "iemocap_audio_matching.csv"

    if records:
        with open(
            csv_path,
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=list(records[0].keys())
            )
            writer.writeheader()
            writer.writerows(records)

    # --------------------------------------------------
    # TEXT REPORT
    # --------------------------------------------------

    report_path = REPORT_DIR / "iemocap_audio_matching.txt"

    with open(report_path, "w", encoding="utf-8") as file:

        file.write("IEMOCAP UTTERANCE AUDIO MATCHING\n")
        file.write("=" * 70 + "\n\n")

        file.write(f"Real WAV files: {len(wav_files)}\n")
        file.write(f"Evaluation files: {len(evaluation_files)}\n")
        file.write(f"Annotated utterances: {total_annotated}\n")
        file.write(f"Matched audio: {matched_count}\n")
        file.write(f"Missing audio: {len(missing_audio)}\n")
        file.write(f"Invalid audio: {len(invalid_audio)}\n")
        file.write(f"Duplicate matches: {len(duplicate_audio)}\n")
        file.write(
            f"Duration matches: {matching_durations}\n"
        )
        file.write(
            f"Duration mismatches: {len(duration_mismatches)}\n\n"
        )

        file.write("MISSING AUDIO\n")
        for turn_id in missing_audio:
            file.write(f"{turn_id}\n")

        file.write("\nDUPLICATE AUDIO MATCHES\n")
        for turn_id in duplicate_audio:
            file.write(f"{turn_id}\n")

        file.write("\nINVALID AUDIO\n")
        for path in invalid_audio:
            file.write(f"{path}\n")

        file.write("\nDURATION MISMATCHES\n")
        for record in duration_mismatches:
            file.write(
                f"{record['turn_id']}: "
                f"annotated={record['expected_duration']:.3f}s, "
                f"audio={record['actual_duration']:.3f}s, "
                f"difference={record['duration_difference']:+.3f}s\n"
            )

    print("\n" + "=" * 70)
    print("AUDIO MATCHING COMPLETED")
    print("=" * 70)
    print(f"CSV: {csv_path}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
