from pathlib import Path
import soundfile as sf
import pandas as pd

DATA_DIR = Path("data/raw/TESS")
OUTPUT_DIR = Path("data/processed/TESS")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

records = []

for file in sorted(DATA_DIR.glob("*.wav")):
    parts = file.stem.split("_")

    speaker = parts[0]
    emotion = parts[-1]

    info = sf.info(file)

    records.append({
        "filename": file.name,
        "speaker": speaker,
        "emotion": emotion,
        "duration": round(info.duration, 3),
        "sample_rate": info.samplerate
    })

df = pd.DataFrame(records)

output_file = OUTPUT_DIR / "tess_metadata.csv"
df.to_csv(output_file, index=False)

print("Вкупно снимки:", len(df))
print("\nРаспределба по емоции:")
print(df["emotion"].value_counts().sort_index())

print("\nРаспределба по говорници:")
print(df["speaker"].value_counts())

print("\nCSV зачуван во:", output_file)