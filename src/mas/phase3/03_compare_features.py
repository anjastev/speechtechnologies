
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

FEATURES_PATH = ROOT / "data/processed/MAS/mas_audio_features.csv"
OUTPUT_DIR = ROOT / "data/processed/MAS/reports/phase3"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(FEATURES_PATH)

metadata_columns = ["filename", "source_video", "target"]
feature_columns = [
    col for col in df.columns
    if col not in metadata_columns
]

no_stress = df[df["target"] == "no_stress"]
stress = df[df["target"] == "stress"]

results = []

for feature in feature_columns:
    a = no_stress[feature].astype(float)
    b = stress[feature].astype(float)

    mean_no_stress = a.mean()
    mean_stress = b.mean()

    std_no_stress = a.std()
    std_stress = b.std()

    pooled_std = np.sqrt(
        (
            (len(a) - 1) * std_no_stress**2
            + (len(b) - 1) * std_stress**2
        )
        / (len(a) + len(b) - 2)
    )

    cohens_d = (
        (mean_stress - mean_no_stress) / pooled_std
        if pooled_std > 0 else 0
    )

    results.append({
        "feature": feature,
        "no_stress_mean": mean_no_stress,
        "stress_mean": mean_stress,
        "mean_difference": mean_stress - mean_no_stress,
        "cohens_d": cohens_d,
        "absolute_cohens_d": abs(cohens_d)
    })

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "absolute_cohens_d",
    ascending=False
)

output_csv = OUTPUT_DIR / "feature_class_comparison.csv"
results_df.to_csv(output_csv, index=False)

print("=" * 60)
print("FEATURE COMPARISON BY CLASS")
print("=" * 60)

print("\nTOP 10 FEATURES BY ABSOLUTE COHEN'S D")

print(
    results_df[
        [
            "feature",
            "no_stress_mean",
            "stress_mean",
            "cohens_d"
        ]
    ].head(10).to_string(index=False)
)

# Plot top 10
top = results_df.head(10).sort_values("absolute_cohens_d")

fig, ax = plt.subplots(figsize=(10, 6))

ax.barh(
    top["feature"],
    top["cohens_d"]
)

ax.axvline(0, linewidth=1)
ax.set_title("Top 10 Features - Difference Between Classes")
ax.set_xlabel("Cohen's d (stress relative to no_stress)")
ax.set_ylabel("Audio feature")
ax.grid(axis="x", alpha=0.3)

fig.tight_layout()

chart_path = OUTPUT_DIR / "top_feature_differences.png"
fig.savefig(chart_path, dpi=300)
plt.close(fig)

print(f"\nCSV saved to: {output_csv}")
print(f"Chart saved to: {chart_path}")
