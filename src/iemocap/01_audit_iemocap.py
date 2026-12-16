
from pathlib import Path
from collections import Counter, defaultdict
import json
import wave

# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_ROOT = PROJECT_ROOT / "data" / "raw"
REPORT_DIR = PROJECT_ROOT / "reports" / "iemocap"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

EXPECTED_SESSIONS = {
    "Session1", "Session2", "Session3", "Session4", "Session5"
}


def find_iemocap_root():
    """Find the directory containing the five IEMOCAP sessions."""

    candidates = []

    for directory in [RAW_ROOT] + [
        p for p in RAW_ROOT.rglob("*") if p.is_dir()
    ]:
        if directory.name.lower().startswith("iemocap"):
            candidates.append(directory)

    for directory in candidates:
        child_names = {
            p.name for p in directory.iterdir() if p.is_dir()
        }

        if EXPECTED_SESSIONS.issubset(child_names):
            return directory

    # Fallback: search for a directory containing Session1-Session5
    for directory in RAW_ROOT.rglob("*"):
        if not directory.is_dir():
            continue

        try:
            child_names = {
                p.name for p in directory.iterdir() if p.is_dir()
            }
        except PermissionError:
            continue

        if EXPECTED_SESSIONS.issubset(child_names):
            return directory

    return None


def inspect_wav(path):
    """Read WAV metadata without loading the complete audio."""

    try:
        with wave.open(str(path), "rb") as wav:
            frames = wav.getnframes()
            sample_rate = wav.getframerate()

            return {
                "sample_rate": sample_rate,
                "channels": wav.getnchannels(),
                "duration": round(frames / sample_rate, 3)
                if sample_rate else None,
                "sample_width": wav.getsampwidth()
            }

    except Exception:
        return None


def main():

    print("=" * 65)
    print("IEMOCAP DATASET AUDIT")
    print("=" * 65)

    if not RAW_ROOT.exists():
        print(f"ERROR: Raw directory not found: {RAW_ROOT}")
        return

    print(f"\nSearching in: {RAW_ROOT}")

    dataset_root = find_iemocap_root()

    if dataset_root is None:
        print("\nERROR: Could not automatically find IEMOCAP.")
        print("Expected a directory containing Session1-Session5.")
        print("\nAvailable directories in data/raw:")

        for item in RAW_ROOT.iterdir():
            if item.is_dir():
                print(f"  - {item.name}")

        return

    print(f"\nIEMOCAP found: {dataset_root}")

    # --------------------------------------------------------
    # 1. GENERAL FILE COUNTS
    # --------------------------------------------------------

    all_files = [
        p for p in dataset_root.rglob("*") if p.is_file()
    ]

    extension_counts = Counter(
        p.suffix.lower() if p.suffix else "[no extension]"
        for p in all_files
    )

    print("\n1. GENERAL DATASET INFORMATION")
    print("-" * 65)
    print(f"Total files: {len(all_files)}")
    print(f"Total size: {sum(p.stat().st_size for p in all_files) / (1024**3):.2f} GB")

    print("\nFile extensions:")

    for extension, count in extension_counts.most_common():
        print(f"{extension}: {count}")

    # --------------------------------------------------------
    # 2. SESSION DISTRIBUTION
    # --------------------------------------------------------

    print("\n2. SESSION DISTRIBUTION")
    print("-" * 65)

    session_results = {}

    for session_name in sorted(EXPECTED_SESSIONS):

        session_path = dataset_root / session_name

        if not session_path.exists():
            print(f"{session_name}: MISSING")
            continue

        session_files = [
            p for p in session_path.rglob("*") if p.is_file()
        ]

        session_extensions = Counter(
            p.suffix.lower() for p in session_files
        )

        session_results[session_name] = {
            "total_files": len(session_files),
            "extensions": dict(session_extensions)
        }

        print(f"\n{session_name}: {len(session_files)} files")

        for extension, count in session_extensions.most_common():
            print(f"  {extension}: {count}")

    # --------------------------------------------------------
    # 3. DIRECTORY STRUCTURE
    # --------------------------------------------------------

    print("\n3. IMPORTANT DIRECTORY STRUCTURE")
    print("-" * 65)

    structure_keywords = [
        "dialog",
        "impro",
        "script",
        "emotion",
        "evaluation",
        "transcript",
        "wav",
        "audio"
    ]

    structure_counts = defaultdict(int)

    for directory in dataset_root.rglob("*"):
        if directory.is_dir():
            name = directory.name.lower()

            for keyword in structure_keywords:
                if keyword in name:
                    structure_counts[keyword] += 1

    for keyword, count in sorted(structure_counts.items()):
        print(f"{keyword}: {count} directories")

    # --------------------------------------------------------
    # 4. AUDIO FILES
    # --------------------------------------------------------

    print("\n4. AUDIO FILES")
    print("-" * 65)

    audio_files = [
        p for p in all_files
        if p.suffix.lower() in [".wav", ".flac", ".mp3"]
    ]

    print(f"Total audio files: {len(audio_files)}")

    audio_samples = []

    for audio_path in audio_files[:10]:
        metadata = inspect_wav(audio_path)

        sample = {
            "file": str(audio_path.relative_to(dataset_root)),
            "metadata": metadata
        }

        audio_samples.append(sample)

        print(f"\n{sample['file']}")

        if metadata:
            print(f"  Sample rate: {metadata['sample_rate']} Hz")
            print(f"  Channels: {metadata['channels']}")
            print(f"  Duration: {metadata['duration']} sec")
        else:
            print("  WAV metadata unavailable or unsupported format.")

    # --------------------------------------------------------
    # 5. ANNOTATION / EVALUATION FILES
    # --------------------------------------------------------

    print("\n5. ANNOTATION AND EVALUATION FILES")
    print("-" * 65)

    annotation_files = [
        p for p in all_files
        if any(
            keyword in str(p.parent).lower()
            or keyword in p.name.lower()
            for keyword in [
                "emoevaluation",
                "evaluation",
                "annotation",
                "transcript"
            ]
        )
        and p.suffix.lower() in [".txt", ".csv", ".tsv"]
    ]

    print(f"Potential annotation/transcription files: {len(annotation_files)}")

    annotation_samples = []

    for annotation_path in annotation_files[:10]:

        relative_path = str(
            annotation_path.relative_to(dataset_root)
        )

        try:
            with open(
                annotation_path,
                "r",
                encoding="utf-8",
                errors="replace"
            ) as file:
                preview = file.read(1200)

        except Exception as error:
            preview = f"Could not read file: {error}"

        annotation_samples.append({
            "file": relative_path,
            "preview": preview
        })

        print(f"\n--- {relative_path} ---")
        print(preview[:700])

    # --------------------------------------------------------
    # 6. SUMMARY
    # --------------------------------------------------------

    report = {
        "dataset_root": str(dataset_root),
        "total_files": len(all_files),
        "total_size_gb": round(
            sum(p.stat().st_size for p in all_files) / (1024**3), 3
        ),
        "extension_counts": dict(extension_counts),
        "sessions": session_results,
        "audio_count": len(audio_files),
        "audio_samples": audio_samples,
        "potential_annotation_count": len(annotation_files),
        "annotation_samples": annotation_samples
    }

    json_path = REPORT_DIR / "iemocap_audit.json"

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    # --------------------------------------------------------
    # 7. TEXT REPORT
    # --------------------------------------------------------

    text_path = REPORT_DIR / "iemocap_audit.txt"

    with open(text_path, "w", encoding="utf-8") as file:

        file.write("IEMOCAP DATASET AUDIT\n")
        file.write("=" * 65 + "\n\n")

        file.write(f"Dataset root: {dataset_root}\n")
        file.write(f"Total files: {len(all_files)}\n")
        file.write(
            f"Total size: {report['total_size_gb']} GB\n"
        )

        file.write("\nFILE EXTENSIONS\n")
        for extension, count in extension_counts.most_common():
            file.write(f"{extension}: {count}\n")

        file.write("\nSESSIONS\n")
        for session, details in session_results.items():
            file.write(
                f"{session}: {details['total_files']} files\n"
            )

        file.write("\nAUDIO FILES\n")
        file.write(f"Total: {len(audio_files)}\n")

        for sample in audio_samples:
            file.write(f"\n{sample['file']}\n")
            file.write(
                json.dumps(sample["metadata"], ensure_ascii=False)
                + "\n"
            )

        file.write("\nANNOTATION / TRANSCRIPTION FILES\n")
        file.write(f"Total: {len(annotation_files)}\n")

        for sample in annotation_samples:
            file.write(f"\n--- {sample['file']} ---\n")
            file.write(sample["preview"] + "\n")

    print("\n" + "=" * 65)
    print("AUDIT COMPLETED")
    print("=" * 65)

    print(f"Text report: {text_path}")
    print(f"JSON report: {json_path}")


if __name__ == "__main__":
    main()
