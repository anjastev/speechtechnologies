
from pathlib import Path
from collections import Counter
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "reports/paper/phase1"
OUT.mkdir(parents=True, exist_ok=True)

AUDIO = {".wav", ".mp3", ".flac", ".m4a", ".ogg"}
VIDEO = {".mp4", ".avi", ".mov", ".mkv"}
TABULAR = {".csv", ".tsv", ".parquet", ".xlsx"}

results = []

for stage in ["raw", "processed"]:

    base = ROOT / "data" / stage

    if not base.exists():
        print("Missing directory:", base)
        continue

    for dataset in sorted(base.iterdir()):

        if not dataset.is_dir():
            continue

        files = [
            p for p in dataset.rglob("*")
            if p.is_file()
        ]

        extensions = Counter(
            p.suffix.lower() for p in files
        )

        result = {
            "stage": stage,
            "dataset": dataset.name,
            "total_files": len(files),
            "audio_files": sum(
                p.suffix.lower() in AUDIO for p in files
            ),
            "video_files": sum(
                p.suffix.lower() in VIDEO for p in files
            ),
            "tabular_files": sum(
                p.suffix.lower() in TABULAR for p in files
            ),
            "json_files": extensions[".json"],
            "empty_files": sum(
                p.stat().st_size == 0 for p in files
            ),
            "size_mb": round(
                sum(p.stat().st_size for p in files)
                / 1024**2, 2
            ),
            "extensions": str(dict(extensions))
        }

        results.append(result)

df = pd.DataFrame(results)
df.to_csv(
    OUT / "dataset_inventory.csv",
    index=False,
    encoding="utf-8-sig"
)

print("=" * 70)
print("DATASET AUDIT")
print("=" * 70)

if not df.empty:
    print(df.drop(columns=["extensions"]).to_string(index=False))
else:
    print("No dataset directories found.")

print("\nSaved:", OUT / "dataset_inventory.csv")
