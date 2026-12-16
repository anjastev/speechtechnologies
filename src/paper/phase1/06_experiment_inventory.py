
from pathlib import Path
from collections import Counter
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "reports/paper/phase1"
OUT.mkdir(parents=True, exist_ok=True)

results = []

for directory in ["src", "reports", "data/processed", "research"]:

    base = ROOT / directory

    if not base.exists():
        continue

    for path in sorted(base.rglob("*")):

        if not path.is_file():
            continue

        relative = path.relative_to(ROOT)

        if "__pycache__" in relative.parts:
            continue

        if relative.parts[:2] in [
            ("src", "paper"),
            ("reports", "paper")
        ]:
            continue

        ext = path.suffix.lower()

        if ext == ".py":
            category = "script"
        elif ext in {".png", ".jpg", ".svg", ".pdf"}:
            category = "figure_or_document"
        elif ext in {".csv", ".json", ".xlsx", ".tsv"}:
            category = "structured_data"
        elif ext in {".txt", ".md", ".log"}:
            category = "report"
        else:
            continue

        results.append({
            "directory": directory,
            "category": category,
            "file": relative.as_posix(),
            "size_bytes": path.stat().st_size,
            "empty": path.stat().st_size == 0
        })

df = pd.DataFrame(results)

df.to_csv(
    OUT / "experiment_inventory.csv",
    index=False,
    encoding="utf-8-sig"
)

print("=" * 70)
print("EXPERIMENT INVENTORY")
print("=" * 70)

print("Total artifacts:", len(df))

if not df.empty:
    print("\nARTIFACT TYPES")
    for name, count in Counter(df["category"]).items():
        print(f"{name}: {count}")

    print("\nBY DIRECTORY")
    print(df.groupby(
        ["directory", "category"]
    ).size().to_string())

    print("\nEMPTY ARTIFACTS")
    empty = df[df["empty"]]
    print(empty["file"].to_string(index=False))

print("\nSaved to:", OUT)
