
from pathlib import Path
from collections import Counter
import json
import wave

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_ROOT = PROJECT_ROOT / "data" / "raw" / "IEMOCAP"
REPORT_DIR = PROJECT_ROOT / "reports" / "iemocap"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

SESSIONS = [f"Session{i}" for i in range(1, 6)]


def is_real_file(path):
    return (
        path.is_file()
        and not path.name.startswith("._")
        and path.name != ".DS_Store"
    )


def read_wav_metadata(path):
    try:
        with wave.open(str(path), "rb") as wav:
            sample_rate = wav.getframerate()
            frames = wav.getnframes()

            return {
                "sample_rate": sample_rate,
                "channels": wav.getnchannels(),
                "duration": round(frames / sample_rate, 3),
                "sample_width": wav.getsampwidth()
            }
    except Exception as error:
        return {"error": str(error)}


def read_preview(path, limit=1800):
    try:
        return path.read_text(
            encoding="utf-8",
            errors="replace"
        )[:limit]
    except Exception as error:
        return f"READ ERROR: {error}"


def main():
    print("=" * 70)
    print("IEMOCAP CLEAN AUDIT")
    print("=" * 70)

    if not DATASET_ROOT.exists():
        print(f"Dataset not found: {DATASET_ROOT}")
        return

    all_files = [
        p for p in DATASET_ROOT.rglob("*")
        if is_real_file(p)
    ]

    print(f"\nReal files (excluding ._ and .DS_Store): {len(all_files)}")

    extensions = Counter(
        p.suffix.lower() if p.suffix else "[no extension]"
        for p in all_files
    )

    print("\n1. FILE EXTENSIONS")
    print("-" * 70)

    for ext, count in extensions.most_common():
        print(f"{ext}: {count}")

    # --------------------------------------------------
    # SESSION COUNTS
    # --------------------------------------------------

    print("\n2. SESSION COUNTS")
    print("-" * 70)

    session_report = {}

    for session_name in SESSIONS:
        session_path = DATASET_ROOT / session_name

        if not session_path.exists():
            print(f"{session_name}: MISSING")
            continue

        files = [
            p for p in session_path.rglob("*")
            if is_real_file(p)
        ]

        counts = Counter(
            p.suffix.lower() if p.suffix else "[no extension]"
            for p in files
        )

        session_report[session_name] = {
            "total_files": len(files),
            "extensions": dict(counts)
        }

        print(f"\n{session_name}: {len(files)} files")

        for ext, count in counts.most_common():
            print(f"  {ext}: {count}")

    # --------------------------------------------------
    # AUDIO INSPECTION
    # --------------------------------------------------

    audio_files = [
        p for p in all_files
        if p.suffix.lower() == ".wav"
    ]

    print("\n3. REAL WAV AUDIO")
    print("-" * 70)
    print(f"Total real WAV files: {len(audio_files)}")

    audio_samples = []

    for path in audio_files[:15]:
        metadata = read_wav_metadata(path)

        relative = str(path.relative_to(DATASET_ROOT))

        audio_samples.append({
            "file": relative,
            "metadata": metadata
        })

        print(f"\n{relative}")
        print(json.dumps(metadata, ensure_ascii=False))

    # --------------------------------------------------
    # EMOTION EVALUATION FILES
    # --------------------------------------------------

    evaluation_files = [
        p for p in all_files
        if "emoevaluation" in str(p.parent).lower()
        and p.suffix.lower() == ".txt"
    ]

    print("\n4. EMOTION EVALUATION FILES")
    print("-" * 70)
    print(f"Evaluation files: {len(evaluation_files)}")

    evaluation_samples = []

    for path in evaluation_files[:8]:
        relative = str(path.relative_to(DATASET_ROOT))
        preview = read_preview(path)

        evaluation_samples.append({
            "file": relative,
            "preview": preview
        })

        print(f"\n--- {relative} ---")
        print(preview[:1000])

    # --------------------------------------------------
    # TRANSCRIPTIONS
    # --------------------------------------------------

    transcript_files = [
        p for p in all_files
        if "transcription" in str(p.parent).lower()
        and p.suffix.lower() == ".txt"
    ]

    print("\n5. TRANSCRIPTION FILES")
    print("-" * 70)
    print(f"Transcription files: {len(transcript_files)}")

    transcript_samples = []

    for path in transcript_files[:5]:
        relative = str(path.relative_to(DATASET_ROOT))
        preview = read_preview(path)

        transcript_samples.append({
            "file": relative,
            "preview": preview
        })

        print(f"\n--- {relative} ---")
        print(preview[:1000])

    # --------------------------------------------------
    # REPORT
    # --------------------------------------------------

    report = {
        "dataset_root": str(DATASET_ROOT),
        "real_file_count": len(all_files),
        "extension_counts": dict(extensions),
        "sessions": session_report,
        "real_wav_count": len(audio_files),
        "audio_samples": audio_samples,
        "evaluation_file_count": len(evaluation_files),
        "evaluation_samples": evaluation_samples,
        "transcription_file_count": len(transcript_files),
        "transcription_samples": transcript_samples
    }

    json_path = REPORT_DIR / "iemocap_clean_audit.json"

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    text_path = REPORT_DIR / "iemocap_clean_audit.txt"

    with open(text_path, "w", encoding="utf-8") as file:
        file.write("IEMOCAP CLEAN AUDIT\n")
        file.write("=" * 70 + "\n\n")
        file.write(f"Real files: {len(all_files)}\n")
        file.write(f"Real WAV files: {len(audio_files)}\n")
        file.write(f"Evaluation files: {len(evaluation_files)}\n")
        file.write(f"Transcription files: {len(transcript_files)}\n\n")

        file.write("EXTENSIONS\n")
        for ext, count in extensions.most_common():
            file.write(f"{ext}: {count}\n")

        file.write("\nEVALUATION SAMPLES\n")
        for sample in evaluation_samples:
            file.write(f"\n--- {sample['file']} ---\n")
            file.write(sample["preview"] + "\n")

        file.write("\nTRANSCRIPTION SAMPLES\n")
        for sample in transcript_samples:
            file.write(f"\n--- {sample['file']} ---\n")
            file.write(sample["preview"] + "\n")

    print("\n" + "=" * 70)
    print("CLEAN AUDIT COMPLETED")
    print("=" * 70)
    print(f"Text report: {text_path}")
    print(f"JSON report: {json_path}")


if __name__ == "__main__":
    main()
