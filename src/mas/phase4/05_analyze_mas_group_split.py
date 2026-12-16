
from pathlib import Path
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[3]

INPUT_FILE = (
    ROOT_DIR
    / "data"
    / "processed"
    / "Combined"
    / "mas_verbio_combined_5s.csv"
)

REPORT_DIR = ROOT_DIR / "reports" / "mas"
REPORT_FILE = REPORT_DIR / "mas_group_split_analysis.txt"


def main():
    print("=" * 65)
    print("MAS GROUP SPLIT ANALYSIS")
    print("=" * 65)

    df = pd.read_csv(INPUT_FILE)

    mas = df[df["dataset_source"] == "MAS"].copy()

    if mas.empty:
        raise ValueError("No MAS rows found.")

    required = ["source_video", "target", "window_index"]

    missing = [col for col in required if col not in mas.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if mas["source_video"].isna().any():
        raise ValueError("MAS contains missing source_video values.")

    print(f"MAS windows: {len(mas)}")
    print(f"Unique source videos: {mas['source_video'].nunique()}")
    print()

    print("CLASS DISTRIBUTION")
    print("-" * 65)
    print(mas["target"].value_counts().to_string())

    print()
    print("WINDOWS PER SOURCE VIDEO")
    print("-" * 65)

    group_sizes = (
        mas.groupby("source_video")
        .agg(
            windows=("window_index", "count"),
            stress_windows=("target", lambda x: (x == "stress").sum()),
            no_stress_windows=("target", lambda x: (x == "no_stress").sum()),
        )
        .sort_values("windows", ascending=False)
    )

    print(group_sizes.to_string())

    print()
    print("GROUP SIZE SUMMARY")
    print("-" * 65)
    print(group_sizes["windows"].describe().to_string())

    print()
    print("CLASS DISTRIBUTION PER SOURCE VIDEO")
    print("-" * 65)

    mixed_groups = group_sizes[
        (group_sizes["stress_windows"] > 0)
        & (group_sizes["no_stress_windows"] > 0)
    ]

    print(f"Videos containing both labels: {len(mixed_groups)}")
    print(f"Videos containing one label only: {len(group_sizes) - len(mixed_groups)}")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    report = [
        "MAS GROUP SPLIT ANALYSIS",
        "=" * 65,
        f"MAS windows: {len(mas)}",
        f"Unique source videos: {mas['source_video'].nunique()}",
        "",
        "CLASS DISTRIBUTION",
        mas["target"].value_counts().to_string(),
        "",
        "WINDOWS PER SOURCE VIDEO",
        group_sizes.to_string(),
        "",
        "GROUP SIZE SUMMARY",
        group_sizes["windows"].describe().to_string(),
        "",
        f"Videos containing both labels: {len(mixed_groups)}",
        f"Videos containing one label only: {len(group_sizes) - len(mixed_groups)}",
    ]

    REPORT_FILE.write_text("\n".join(report), encoding="utf-8")

    print()
    print(f"Report saved: {REPORT_FILE}")
    print("=" * 65)


if __name__ == "__main__":
    main()
