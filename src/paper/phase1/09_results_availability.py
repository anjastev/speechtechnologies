
from pathlib import Path
import pandas as pd
import re

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "reports/paper/phase1"
OUT.mkdir(parents=True, exist_ok=True)

PATTERNS = {
    "accuracy": r"\baccuracy\b",
    "f1": r"\bf1\b|f1_score|macro_f1|f1_macro",
    "precision": r"precision",
    "recall": r"recall",
    "uar": r"\buar\b",
    "mae": r"\bmae\b",
    "rmse": r"\brmse\b",
    "mse": r"\bmse\b",
    "r2": r"\br2\b|r_squared|r²",
    "ccc": r"\bccc\b",
    "pearson": r"pearson",
    "spearman": r"spearman",
    "auc": r"\bauc\b|roc_auc",
    "confusion_matrix": r"confusion.matrix"
}

results = []

for directory in ["reports", "data/processed"]:

    base = ROOT / directory

    for path in sorted(base.rglob("*")):

        if not path.is_file():
            continue

        relative = path.relative_to(ROOT)

        if relative.parts[:2] == ("reports", "paper"):
            continue

        if path.suffix.lower() not in {
            ".csv", ".txt", ".md", ".json", ".log"
        }:
            continue

        try:
            size = path.stat().st_size

            if size == 0:
                results.append({
                    "file": relative.as_posix(),
                    "status": "EMPTY",
                    "metrics": "",
                    "metric_count": 0
                })
                continue

            if path.suffix.lower() == ".csv":
                header = pd.read_csv(path, nrows=0)
                content = " ".join(header.columns)
            else:
                with open(
                    path, encoding="utf-8",
                    errors="replace"
                ) as f:
                    content = f.read(500000)

            content = content.replace("_", " ")

            found = [
                metric for metric, pattern
                in PATTERNS.items()
                if re.search(
                    pattern, content, re.IGNORECASE
                )
            ]

            if found:
                results.append({
                    "file": relative.as_posix(),
                    "status": "METRIC_CANDIDATE",
                    "metrics": ", ".join(found),
                    "metric_count": len(found),
                    "size_bytes": size
                })

        except Exception as e:
            results.append({
                "file": relative.as_posix(),
                "status": f"ERROR: {e}"
            })

df = pd.DataFrame(results)

df.to_csv(
    OUT / "results_availability.csv",
    index=False,
    encoding="utf-8-sig"
)

print("=" * 70)
print("RESULTS AVAILABILITY AUDIT")
print("=" * 70)

print("Candidate result files:", len(df))

if not df.empty:
    print(df.to_string(index=False))

print("\nSaved to:", OUT)
