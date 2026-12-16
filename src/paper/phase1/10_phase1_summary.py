
from pathlib import Path
from datetime import datetime
import pandas as pd
import json

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "reports/paper/phase1"
OUT.mkdir(parents=True, exist_ok=True)

EXPECTED = {
    "Project inventory": "project_inventory_summary.json",
    "Dataset audit": "dataset_inventory.csv",
    "Feature audit": "feature_audit.csv",
    "Split audit": "split_audit.csv",
    "Model inventory": "model_inventory.csv",
    "Experiment inventory": "experiment_inventory.csv",
    "Data leakage audit": "data_leakage_audit.csv",
    "Reproducibility audit": "reproducibility_audit.csv",
    "Results availability": "results_availability.csv"
}

lines = [
    "# Phase 1 - Project Audit",
    "",
    "## Speech Emotion Recognition and Stress Detection",
    "",
    f"Generated: {datetime.now().isoformat(timespec='seconds')}",
    "",
    "## Audit completion",
    "",
    "| Audit | Status |",
    "|---|---|"
]

missing = []

for name, filename in EXPECTED.items():

    path = OUT / filename

    if not path.exists():
        status = "MISSING"
        missing.append(filename)
    elif path.stat().st_size == 0:
        status = "EMPTY"
        missing.append(filename)
    else:
        status = "GENERATED"

    lines.append(f"| {name} | {status} |")

inventory = OUT / "project_inventory_summary.json"

if inventory.exists():

    with open(inventory, encoding="utf-8") as f:
        summary = json.load(f)

    lines.extend([
        "",
        "## Project overview",
        "",
        f"- Total files: {summary['total_files']}",
        f"- Total size GB: {summary['total_size_gb']}",
        f"- Empty files: {len(summary['empty_files'])}"
    ])

def load_csv(filename):

    path = OUT / filename

    if not path.exists():
        return None

    try:
        return pd.read_csv(path)
    except Exception:
        return None

datasets = load_csv("dataset_inventory.csv")

if datasets is not None and not datasets.empty:

    lines.extend([
        "",
        "## Dataset overview",
        "",
        "| Stage | Dataset | Files | Audio | Video |",
        "|---|---|---:|---:|---:|"
    ])

    for _, row in datasets.iterrows():
        lines.append(
            f"| {row['stage']} | {row['dataset']} | "
            f"{row['total_files']} | "
            f"{row['audio_files']} | "
            f"{row['video_files']} |"
        )

for title, filename in [
    ("Feature files", "feature_audit.csv"),
    ("Split files", "split_audit.csv"),
    ("Saved models", "model_inventory.csv"),
    ("Experiment artifacts", "experiment_inventory.csv"),
    ("Research result candidates", "results_availability.csv")
]:

    df = load_csv(filename)

    lines.extend([
        "",
        f"## {title}",
        "",
        f"Records found: {len(df) if df is not None else 'UNKNOWN'}"
    ])

leakage = load_csv("data_leakage_audit.csv")

lines.extend([
    "",
    "## Data leakage review",
    ""
])

if leakage is not None and "status" in leakage.columns:

    for status, count in leakage["status"].value_counts().items():
        lines.append(f"- {status}: {count}")

else:
    lines.append("- No usable automated leakage results.")

lines.extend([
    "",
    "## Scientific validation checklist",
    "",
    "- [ ] Confirm exact dataset sample counts.",
    "- [ ] Confirm final feature definitions.",
    "- [ ] Verify speaker and participant independence.",
    "- [ ] Review preprocessing for data leakage.",
    "- [ ] Verify original experiment configurations.",
    "- [ ] Confirm final held-out test metrics.",
    "- [ ] Separate classification and regression results.",
    "- [ ] Review reproducibility limitations.",
    "",
    "## Phase status",
    ""
])

if missing:
    lines.append("INCOMPLETE: Missing audit artifacts.")
    lines.extend(f"- {x}" for x in missing)
else:
    lines.append(
        "AUTOMATED AUDIT GENERATED. "
        "Manual scientific validation is still required."
    )

report = "\n".join(lines)

(OUT / "phase1_final_report.md").write_text(
    report, encoding="utf-8"
)

print(report)
print("\nSaved:", OUT / "phase1_final_report.md")
