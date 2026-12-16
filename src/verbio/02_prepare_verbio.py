
from pathlib import Path
import re
import pandas as pd
import soundfile as sf

# --------------------------------------------------
# PATHS
# --------------------------------------------------

ROOT = Path("data/raw/VerBIO")
OUTPUT_DIR = Path("data/processed/VerBIO")
REPORT_DIR = Path("reports/verbio")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

ANNOTATION_PATTERN = "*_annotation.csv"
AUDIO_SUFFIX = "_AUDIO_PPT.wav"


# --------------------------------------------------
# LOAD PARTICIPANT SPLITS
# --------------------------------------------------

def load_participant_ids(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing split file: {path}")

    df = pd.read_csv(path)

    # The participant IDs are stored in the first column.
    values = df.iloc[:, 0].dropna().astype(str).str.strip()

    return set(values)


def load_splits():
    train_path = ROOT / "train_pid_annotation.csv"
    test_path = ROOT / "test_pid_annotation.csv"

    train_ids = load_participant_ids(train_path)
    test_ids = load_participant_ids(test_path)

    overlap = train_ids.intersection(test_ids)

    if overlap:
        raise ValueError(
            f"Participants appear in both splits: {sorted(overlap)}"
        )

    print(f"Train participants: {len(train_ids)}")
    print(f"Test participants: {len(test_ids)}")
    print(f"Overlap: {len(overlap)}")

    return train_ids, test_ids


# --------------------------------------------------
# EXTRACT PARTICIPANT ID
# --------------------------------------------------

def extract_participant_id(filename):
    match = re.search(r"_(P\d+)_annotation\.csv$", filename)

    if not match:
        return None

    return match.group(1)


# --------------------------------------------------
# BUILD MANIFEST
# --------------------------------------------------

def main():
    if not ROOT.exists():
        raise FileNotFoundError(
            f"VerBIO directory not found: {ROOT.resolve()}"
        )

    train_ids, test_ids = load_splits()

    annotation_files = sorted(
        ROOT.glob(f"*/Annotation/{ANNOTATION_PATTERN}")
    )

    print(f"\nFound annotation files: {len(annotation_files)}")

    records = []
    missing_audio = []
    invalid_annotations = []
    unassigned_participants = []

    for index, annotation_path in enumerate(
        annotation_files, start=1
    ):
        session = annotation_path.parts[-3]
        participant = extract_participant_id(
            annotation_path.name
        )

        if participant is None:
            invalid_annotations.append(
                str(annotation_path.relative_to(ROOT))
            )
            continue

        audio_path = (
            ROOT
            / session
            / "Audio"
            / f"{session}_{participant}{AUDIO_SUFFIX}"
        )

        if not audio_path.exists():
            missing_audio.append({
                "session": session,
                "participant_id": participant,
                "annotation_path": str(annotation_path)
            })
            continue

        # Determine the original participant split.
        if participant in train_ids:
            split = "train"
        elif participant in test_ids:
            split = "test"
        else:
            split = "unassigned"

            unassigned_participants.append(participant)

        # Validate annotation CSV.
        try:
            annotation_df = pd.read_csv(annotation_path)

            required_columns = [
                "Time (s)", "R1", "R2", "R4", "R5", "Fused"
            ]

            missing_columns = [
                column for column in required_columns
                if column not in annotation_df.columns
            ]

            if missing_columns:
                raise ValueError(
                    f"Missing columns: {missing_columns}"
                )

            if annotation_df.empty:
                raise ValueError("Annotation file is empty.")

            if annotation_df["Fused"].isna().any():
                raise ValueError("Fused contains missing values.")

            if annotation_df["Time (s)"].isna().any():
                raise ValueError("Time contains missing values.")

            # Validate audio metadata.
            audio_info = sf.info(str(audio_path))
            duration = audio_info.frames / audio_info.samplerate

            records.append({
                "session": session,
                "participant_id": participant,
                "split": split,
                "audio_path": str(audio_path),
                "annotation_path": str(annotation_path),
                "audio_duration_seconds": duration,
                "sample_rate": audio_info.samplerate,
                "channels": audio_info.channels,
                "annotation_rows": len(annotation_df),
                "annotation_start": float(
                    annotation_df["Time (s)"].min()
                ),
                "annotation_end": float(
                    annotation_df["Time (s)"].max()
                ),
                "fused_mean": float(
                    annotation_df["Fused"].mean()
                ),
                "fused_min": float(
                    annotation_df["Fused"].min()
                ),
                "fused_max": float(
                    annotation_df["Fused"].max()
                )
            })

        except Exception as error:
            invalid_annotations.append({
                "file": str(annotation_path.relative_to(ROOT)),
                "error": str(error)
            })

        if index % 25 == 0 or index == len(annotation_files):
            print(
                f"Processed {index}/{len(annotation_files)} "
                f"annotations...",
                flush=True
            )

    # --------------------------------------------------
    # SAVE MANIFEST
    # --------------------------------------------------

    manifest = pd.DataFrame(records)

    if manifest.empty:
        raise RuntimeError("No valid audio-annotation pairs found.")

    manifest_path = OUTPUT_DIR / "verbio_manifest.csv"

    manifest.to_csv(
        manifest_path,
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------
    # SAVE REPORT
    # --------------------------------------------------

    report_lines = [
        "VERBIO PREPARATION REPORT",
        "=" * 70,
        f"Total annotation files: {len(annotation_files)}",
        f"Valid audio-annotation pairs: {len(manifest)}",
        f"Missing audio: {len(missing_audio)}",
        f"Invalid annotations: {len(invalid_annotations)}",
        f"Unassigned participant records: {len(unassigned_participants)}",
        "",
        "SPLIT DISTRIBUTION",
        "-" * 70,
        manifest["split"].value_counts().to_string(),
        "",
        "SESSION DISTRIBUTION",
        "-" * 70,
        manifest.groupby(
            ["session", "split"]
        ).size().to_string(),
        "",
        "SAMPLE RATE DISTRIBUTION",
        "-" * 70,
        manifest["sample_rate"].value_counts().to_string(),
        "",
        "CHANNEL DISTRIBUTION",
        "-" * 70,
        manifest["channels"].value_counts().to_string(),
        "",
        "MISSING AUDIO FILES",
        "-" * 70,
    ]

    for item in missing_audio:
        report_lines.append(
            f"{item['session']} | {item['participant_id']}"
        )

    report_lines.extend([
        "",
        "INVALID ANNOTATIONS",
        "-" * 70,
    ])

    for item in invalid_annotations:
        report_lines.append(str(item))

    report_lines.extend([
        "",
        "UNASSIGNED PARTICIPANTS",
        "-" * 70,
        str(sorted(set(unassigned_participants))),
        "",
        f"Manifest: {manifest_path}"
    ])

    report_path = REPORT_DIR / "verbio_preparation_report.txt"

    report_path.write_text(
        "\n".join(report_lines),
        encoding="utf-8"
    )

    # --------------------------------------------------
    # SUMMARY
    # --------------------------------------------------

    print("\n" + "=" * 70)
    print("VERBIO PREPARATION COMPLETED")
    print("=" * 70)

    print(f"Valid pairs: {len(manifest)}")
    print(f"Missing audio: {len(missing_audio)}")
    print(f"Invalid annotations: {len(invalid_annotations)}")

    print("\nSplit distribution:")
    print(manifest["split"].value_counts())

    print("\nSession distribution:")
    print(manifest.groupby(["session", "split"]).size())

    print(f"\nManifest saved: {manifest_path}")
    print(f"Report saved: {report_path}")


if __name__ == "__main__":
    main()
