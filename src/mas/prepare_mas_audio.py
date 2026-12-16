
import csv
import json
import subprocess
from pathlib import Path

# --------------------------------------------------
# PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

VIDEOS_JSON = ROOT / "jsons" / "videos.json"
ANNOTATIONS_JSON = ROOT / "data" / "raw" / "MAS" / "annotations.json"

TEMP_DIR = ROOT / "data" / "raw" / "MAS" / "temp"
CLIPS_DIR = ROOT / "data" / "raw" / "MAS" / "clips"

CSV_OUTPUT = ROOT / "data" / "processed" / "MAS" / "mas_audio_metadata.csv"

SAMPLE_RATE = 16000

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

TEMP_DIR.mkdir(parents=True, exist_ok=True)
CLIPS_DIR.mkdir(parents=True, exist_ok=True)
CSV_OUTPUT.parent.mkdir(parents=True, exist_ok=True)

with open(VIDEOS_JSON, "r", encoding="utf-8") as f:
    videos = json.load(f)

with open(ANNOTATIONS_JSON, "r", encoding="utf-8") as f:
    annotations = json.load(f)

print(f"Source videos: {len(videos)}")
print(f"Annotated clips: {len(annotations)}")

# --------------------------------------------------
# DOWNLOAD AND PROCESS
# --------------------------------------------------

metadata = []
successful = 0
failed = 0
skipped = 0

for video_index, (video_name, video_data) in enumerate(videos.items()):

    url = video_data[0]
    segments = video_data[1]

    # Unique temporary name for each source video
    source_prefix = f"source_{video_index:03d}"

    print(f"\n[{video_index + 1}/{len(videos)}] Processing: {video_name}")

    # Find previously downloaded source audio
    existing_files = [
        p for p in TEMP_DIR.glob(f"{source_prefix}.*")
        if not p.name.endswith(".part")
    ]

    if existing_files:
        source_audio = existing_files[0]
        print(f"Using existing audio: {source_audio.name}")

    else:
        # Download source audio only once
        command = [
            "python", "-m", "yt_dlp",
            "--no-playlist",
            "-f", "bestaudio",
            "-o", str(TEMP_DIR / f"{source_prefix}.%(ext)s"),
            url
        ]

        result = subprocess.run(command)

        if result.returncode != 0:
            print(f"Download failed: {video_name}")
            failed += len(segments)
            continue

        downloaded_files = [
            p for p in TEMP_DIR.glob(f"{source_prefix}.*")
            if not p.name.endswith(".part")
        ]

        if not downloaded_files:
            print(f"Downloaded file not found: {video_name}")
            failed += len(segments)
            continue

        source_audio = downloaded_files[0]

    # --------------------------------------------------
    # EXTRACT INDIVIDUAL AUDIO SEGMENTS
    # --------------------------------------------------

    for start, duration, original_filename in segments:

        clip_name = Path(original_filename).stem
        output_wav = CLIPS_DIR / f"{clip_name}.wav"

        labels = annotations.get(original_filename)

        if labels is None:
            print(f"Missing annotation: {original_filename}")
            failed += 1
            continue

        # Preserve all original MAS annotations.
        # Binary target uses vocal/audio-related annotations.
        if "no stress" in labels:
            target = "no_stress"
        elif "audio stress" in labels or "prosodic stress" in labels:
            target = "stress"
        else:
            target = "review"

        if output_wav.exists():
            skipped += 1
            print(f"Already exists: {output_wav.name}")
        else:
            command = [
                "ffmpeg",
                "-y",
                "-ss", str(start),
                "-i", str(source_audio),
                "-t", str(duration),
                "-vn",
                "-ac", "1",
                "-ar", str(SAMPLE_RATE),
                "-c:a", "pcm_s16le",
                str(output_wav)
            ]

            result = subprocess.run(
                command,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL
            )

            if result.returncode != 0 or not output_wav.exists():
                print(f"Extraction failed: {original_filename}")
                failed += 1
                continue

            successful += 1
            print(f"Created: {output_wav.name}")

        metadata.append({
            "filename": output_wav.name,
            "source_video": video_name,
            "source_url": url,
            "start": start,
            "duration": duration,
            "original_labels": ";".join(labels),
            "target": target,
            "audio_path": str(output_wav.relative_to(ROOT))
        })

# --------------------------------------------------
# SAVE METADATA CSV
# --------------------------------------------------

fieldnames = [
    "filename",
    "source_video",
    "source_url",
    "start",
    "duration",
    "original_labels",
    "target",
    "audio_path"
]

with open(CSV_OUTPUT, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(metadata)

# --------------------------------------------------
# SUMMARY
# --------------------------------------------------

print("\n" + "=" * 45)
print("MAS AUDIO PROCESSING FINISHED")
print("=" * 45)

print(f"New clips created: {successful}")
print(f"Already existing: {skipped}")
print(f"Failed clips: {failed}")
print(f"Metadata rows: {len(metadata)}")
print(f"CSV saved to: {CSV_OUTPUT}")
