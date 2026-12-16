
import json
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

with open(ROOT / "data/raw/MAS/annotations.json", encoding="utf-8") as f:
    annotations = json.load(f)

with open(ROOT / "jsons/videos.json", encoding="utf-8") as f:
    videos = json.load(f)

with open(ROOT / "data/processed/MAS/mas_audio_metadata.csv",
          encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))

have = {Path(row["filename"]).stem for row in rows}
missing = {Path(name).stem for name in annotations} - have

print("Missing clips:", len(missing))

for video_index, (video_name, video_data) in enumerate(videos.items()):
    url, segments = video_data

    matching = [
        segment for segment in segments
        if Path(segment[2]).stem in missing
    ]

    if matching:
        temp_files = list(
            (ROOT / "data/raw/MAS/temp").glob(
                f"source_{video_index:03d}.*"
            )
        )

        print(f"\nVIDEO {video_index:03d}: {video_name}")
        print("URL:", url)
        print("Temporary audio exists:", bool(temp_files))

        for segment in matching:
            print("MISSING:", segment[2])
