
from pathlib import Path
import pandas as pd

MAS_PATH = Path("data/processed/MAS/mas_audio_features.csv")

VERBIO_PATH = Path(
    "data/processed/VerBIO/verbio_audio_features_mas_compatible.csv"
)

REPORT_PATH = Path(
    "reports/verbio/stress_label_comparison.txt"
)


def main():

    mas = pd.read_csv(MAS_PATH)
    verbio = pd.read_csv(VERBIO_PATH)

    lines = []

    lines.append("=" * 70)
    lines.append("MAS - VERBIO STRESS LABEL COMPARISON")
    lines.append("=" * 70)

    # MAS labels
    lines.append("\n1. MAS TARGET DISTRIBUTION")
    lines.append("-" * 70)

    if "target" not in mas.columns:
        raise ValueError("MAS dataset does not contain 'target' column.")

    mas_counts = mas["target"].value_counts(dropna=False)

    for label, count in mas_counts.items():
        percentage = count / len(mas) * 100
        lines.append(
            f"{label}: {count} recordings ({percentage:.2f}%)"
        )

    # VerBIO continuous annotations
    lines.append("\n2. VERBIO FUSED MEAN DISTRIBUTION")
    lines.append("-" * 70)

    if "fused_mean" not in verbio.columns:
        raise ValueError(
            "VerBIO dataset does not contain 'fused_mean'."
        )

    fused = pd.to_numeric(
        verbio["fused_mean"],
        errors="coerce"
    )

    lines.append(f"Valid values: {fused.notna().sum()}")
    lines.append(f"Missing values: {fused.isna().sum()}")

    stats = fused.describe(
        percentiles=[0.10, 0.25, 0.50, 0.75, 0.90]
    )

    lines.append("\nDescriptive statistics:")

    for name, value in stats.items():
        lines.append(f"{name}: {value:.6f}")

    # Distribution intervals for inspection only.
    lines.append("\n3. FUSED MEAN VALUE INTERVALS")
    lines.append("-" * 70)

    bins = [
        0.0, 0.1, 0.2, 0.3, 0.4,
        0.5, 0.6, 0.7, 0.8, 0.9, 1.0
    ]

    interval_counts = pd.cut(
        fused,
        bins=bins,
        include_lowest=True
    ).value_counts(sort=False)

    for interval, count in interval_counts.items():
        percentage = count / fused.notna().sum() * 100
        lines.append(
            f"{interval}: {count} recordings ({percentage:.2f}%)"
        )

    # Split distribution
    lines.append("\n4. VERBIO DISTRIBUTION BY SPLIT")
    lines.append("-" * 70)

    if "split" in verbio.columns:

        split_stats = verbio.groupby("split")["fused_mean"].agg(
            ["count", "mean", "std", "min", "median", "max"]
        )

        lines.append(split_stats.to_string())

    # Session distribution
    lines.append("\n5. VERBIO DISTRIBUTION BY SESSION")
    lines.append("-" * 70)

    if "session" in verbio.columns:

        session_stats = verbio.groupby("session")["fused_mean"].agg(
            ["count", "mean", "std", "min", "median", "max"]
        )

        lines.append(session_stats.to_string())

    lines.append("\n6. METHODOLOGICAL NOTE")
    lines.append("-" * 70)
    lines.append(
        "MAS uses categorical target labels, while VerBIO uses "
        "continuous fused annotation values."
    )
    lines.append(
        "No binary threshold has been applied."
    )
    lines.append(
        "A common target definition must be justified before merging."
    )

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    REPORT_PATH.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    print("\n".join(lines))
    print(f"\nReport saved to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
