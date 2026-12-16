
from pathlib import Path
import pandas as pd
import json

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "reports/paper/phase1"
OUT.mkdir(parents=True, exist_ok=True)

EXTENSIONS = {
    ".joblib", ".pkl", ".pickle",
    ".pt", ".pth", ".onnx", ".h5",
    ".keras", ".safetensors", ".ckpt"
}

results = []
metadata = {}

for path in sorted((ROOT / "models").rglob("*")):

    if not path.is_file():
        continue

    relative = path.relative_to(ROOT).as_posix()

    if path.suffix.lower() == ".json":
        try:
            with open(path, encoding="utf-8") as f:
                metadata[relative] = json.load(f)
        except Exception as e:
            metadata[relative] = {"error": str(e)}

    if path.suffix.lower() not in EXTENSIONS:
        continue

    size = path.stat().st_size

    results.append({
        "model": path.name,
        "path": relative,
        "format": path.suffix,
        "size_mb": round(size / 1024**2, 3),
        "status": "NON_EMPTY" if size > 0 else "EMPTY"
    })

df = pd.DataFrame(results)

df.to_csv(
    OUT / "model_inventory.csv",
    index=False,
    encoding="utf-8-sig"
)

with open(OUT / "model_metadata.json",
          "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=2, ensure_ascii=False)

print("=" * 70)
print("MODEL INVENTORY")
print("=" * 70)

print("Total models:", len(df))

if not df.empty:
    print(df.to_string(index=False))

print("\nMetadata files:", len(metadata))
print("\nSaved to:", OUT)
