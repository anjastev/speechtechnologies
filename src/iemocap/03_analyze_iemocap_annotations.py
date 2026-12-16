
from pathlib import Path
from collections import Counter, defaultdict
import re
import csv
import statistics

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_ROOT = PROJECT_ROOT / "data" / "raw" / "IEMOCAP"
REPORT_DIR = PROJECT_ROOT / "reports" / "iemocap"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Example:
# [6.2901 - 8.2357] Ses01F_impro01_F000 neu [2.5000, 2.5000, 2.5000]

ANNOTATION_PATTERN = re.compile(
    r"^\s*\[\s*([\d.]+)\s*-\s*([\d.]+)\s*\]\s+"
    r"(\S+)\s+(\S+)\s+"
    r"\[\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*\]"
)

def main():

    evaluation_files = sorted(
        p for p in DATASET_ROOT.rglob("EmoEvaluation/*.txt")
        if p.is_file()
        and not p.name.startswith("._")
    )

    print("=" * 70)
    print("IEMOCAP ANNOTATION ANALYSIS")
    print("=" * 70)
    print(f"Evaluation files found: {len(evaluation_files)}")

    records = []
    skipped_lines = 0

    for index, path in enumerate(evaluation_files, start=1):

        session = next(
            (f"Session{i}" for i in range(1, 6)
             if f"Session{i}" in path.parts),
            "Unknown"
        )

        filename = path.stem

        for line in path.read_text(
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

            records.append({
                "session": session,
                "dialog": filename,
                "turn_id": turn_id,
                "emotion": emotion.lower(),
                "start": start,
                "end": end,
                "duration": end - start,
                "valence": float(valence),
                "arousal": float(arousal),
                "dominance": float(dominance),
                "dialog_type": (
                    "impro" if "_impro" in filename.lower()
                    else "script" if "_script" in filename.lower()
                    else "other"
                )
            })

        if index % 100 == 0:
            print(f"Processed {index}/{len(evaluation_files)} files...")

    if not records:
        print("ERROR: No annotation records were extracted.")
        print("Check the annotation format and regex.")
        return

    # --------------------------------------------------
    # EMOTION DISTRIBUTION
    # --------------------------------------------------

    emotion_counts = Counter(r["emotion"] for r in records)

    print("\n1. OVERALL EMOTION DISTRIBUTION")
    print("-" * 70)
    print(f"Total annotated utterances: {len(records)}")

    for emotion, count in emotion_counts.most_common():
        percentage = count / len(records) * 100
        print(f"{emotion:12s}: {count:7d} ({percentage:6.2f}%)")

    # --------------------------------------------------
    # SESSION DISTRIBUTION
    # --------------------------------------------------

    print("\n2. DISTRIBUTION BY SESSION")
    print("-" * 70)

    session_emotions = defaultdict(Counter)

    for record in records:
        session_emotions[record["session"]][record["emotion"]] += 1

    for session in sorted(session_emotions):
        total = sum(session_emotions[session].values())
        print(f"\n{session}: {total} utterances")

        for emotion, count in session_emotions[session].most_common():
            print(f"  {emotion}: {count}")

    # --------------------------------------------------
    # DIALOG TYPE
    # --------------------------------------------------

    print("\n3. IMPROVISED VS SCRIPTED")
    print("-" * 70)

    type_emotions = defaultdict(Counter)

    for record in records:
        type_emotions[record["dialog_type"]][record["emotion"]] += 1

    for dialog_type, counts in sorted(type_emotions.items()):
        print(f"\n{dialog_type}: {sum(counts.values())} utterances")

        for emotion, count in counts.most_common():
            print(f"  {emotion}: {count}")

    # --------------------------------------------------
    # VAD STATISTICS
    # --------------------------------------------------

    print("\n4. VALENCE, AROUSAL, DOMINANCE")
    print("-" * 70)

    for field in ["valence", "arousal", "dominance"]:

        values = [r[field] for r in records]

        print(f"\n{field.upper()}")
        print(f"Mean:   {statistics.mean(values):.4f}")
        print(f"Median: {statistics.median(values):.4f}")
        print(f"Min:    {min(values):.4f}")
        print(f"Max:    {max(values):.4f}")

    # --------------------------------------------------
    # DURATION STATISTICS
    # --------------------------------------------------

    durations = [r["duration"] for r in records]

    print("\n5. UTTERANCE DURATION")
    print("-" * 70)
    print(f"Mean:   {statistics.mean(durations):.3f} sec")
    print(f"Median: {statistics.median(durations):.3f} sec")
    print(f"Min:    {min(durations):.3f} sec")
    print(f"Max:    {max(durations):.3f} sec")

    # --------------------------------------------------
    # RECORDS CSV
    # --------------------------------------------------

    csv_path = REPORT_DIR / "iemocap_annotations.csv"

    fieldnames = list(records[0].keys())

    with open(csv_path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    # --------------------------------------------------
    # SUMMARY REPORT
    # --------------------------------------------------

    report_path = REPORT_DIR / "iemocap_annotation_analysis.txt"

    with open(report_path, "w", encoding="utf-8") as file:

        file.write("IEMOCAP ANNOTATION ANALYSIS\n")
        file.write("=" * 70 + "\n\n")

        file.write(f"Evaluation files: {len(evaluation_files)}\n")
        file.write(f"Annotated utterances: {len(records)}\n\n")

        file.write("OVERALL EMOTION DISTRIBUTION\n")

        for emotion, count in emotion_counts.most_common():
            percentage = count / len(records) * 100
            file.write(
                f"{emotion}: {count} ({percentage:.2f}%)\n"
            )

        file.write("\nSESSION DISTRIBUTION\n")

        for session in sorted(session_emotions):
            file.write(f"\n{session}\n")

            for emotion, count in session_emotions[session].most_common():
                file.write(f"{emotion}: {count}\n")

        file.write("\nVAD STATISTICS\n")

        for field in ["valence", "arousal", "dominance"]:
            values = [r[field] for r in records]

            file.write(
                f"\n{field}: mean={statistics.mean(values):.4f}, "
                f"median={statistics.median(values):.4f}, "
                f"min={min(values):.4f}, max={max(values):.4f}\n"
            )

        file.write("\nDURATION STATISTICS\n")
        file.write(
            f"Mean: {statistics.mean(durations):.3f}\n"
        )
        file.write(
            f"Median: {statistics.median(durations):.3f}\n"
        )

    print("\n" + "=" * 70)
    print("ANNOTATION ANALYSIS COMPLETED")
    print("=" * 70)
    print(f"CSV: {csv_path}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
