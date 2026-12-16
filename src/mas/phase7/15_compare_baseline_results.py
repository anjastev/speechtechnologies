
from pathlib import Path
import pandas as pd


# ============================================================
# PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[3]

MAS_DIR = ROOT / "reports/mas/phase7"
VERBIO_DIR = ROOT / "reports/verbio/regression"

OUTPUT_DIR = ROOT / "reports/combined/phase4"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# INPUT FILES
# ============================================================

MAS_CV_FILE = MAS_DIR / "three_model_cv_comparison.csv"
MAS_TEST_FILE = MAS_DIR / "three_model_test_comparison.csv"

VERBIO_CV_FILE = VERBIO_DIR / "verbio_regression_cv_summary.csv"
VERBIO_TEST_FILE = VERBIO_DIR / "verbio_regression_test_metrics.csv"


# ============================================================
# LOAD AND VALIDATE
# ============================================================

def load_csv(path):

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    return pd.read_csv(path)


def print_table(title, dataframe):

    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)

    print(dataframe.to_string(index=False))


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)
    print("MAS + VERBIO - BASELINE MODEL COMPARISON")
    print("=" * 75)

    mas_cv = load_csv(MAS_CV_FILE)
    mas_test = load_csv(MAS_TEST_FILE)

    verbio_cv = load_csv(VERBIO_CV_FILE)
    verbio_test = load_csv(VERBIO_TEST_FILE)

    # --------------------------------------------------------
    # MAS CLASSIFICATION
    # --------------------------------------------------------

    print_table(
        "MAS - CLASSIFICATION CROSS-VALIDATION",
        mas_cv
    )

    print_table(
        "MAS - INDEPENDENT TEST RESULTS",
        mas_test
    )

    # --------------------------------------------------------
    # VERBIO REGRESSION
    # --------------------------------------------------------

    print_table(
        "VERBIO - REGRESSION CROSS-VALIDATION",
        verbio_cv
    )

    print_table(
        "VERBIO - INDEPENDENT TEST RESULTS",
        verbio_test
    )


    # --------------------------------------------------------
    # BEST MAS MODEL
    # --------------------------------------------------------

    mas_metric = "f1_macro"

    if mas_metric not in mas_test.columns:
        raise ValueError(
            f"Expected column '{mas_metric}' not found. "
            f"Available columns: {list(mas_test.columns)}"
        )

    mas_test[mas_metric] = pd.to_numeric(
        mas_test[mas_metric],
        errors="coerce"
    )

    mas_best = mas_test.loc[
        mas_test[mas_metric].idxmax()
    ]

    mas_best_name = mas_best["model"]


    # --------------------------------------------------------
    # BEST VERBIO MODEL
    # --------------------------------------------------------

    verbio_metric = "MAE"

    if verbio_metric not in verbio_test.columns:
        raise ValueError(
            f"Expected column '{verbio_metric}' not found "
            f"in {VERBIO_TEST_FILE.name}. "
            f"Available columns: {list(verbio_test.columns)}"
        )

    verbio_test[verbio_metric] = pd.to_numeric(
        verbio_test[verbio_metric],
        errors="coerce"
    )

    verbio_best = verbio_test.loc[
        verbio_test[verbio_metric].idxmin()
    ]

    verbio_best_name = verbio_best["model"]

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    summary = pd.DataFrame([
        {
            "dataset": "MAS",
            "task": "Binary classification",
            "best_model": mas_best_name,
            "selection_metric": "Macro F1",
            "test_metric_value": mas_best[mas_metric],
        },
        {
            "dataset": "VerBIO",
            "task": "Continuous regression",
            "best_model": verbio_best_name,
            "selection_metric": "MAE",
            "test_metric_value": verbio_best[verbio_metric],
        }
    ])

    summary_path = OUTPUT_DIR / "baseline_model_summary.csv"
    summary.to_csv(summary_path, index=False)

    # --------------------------------------------------------
    # FINAL REPORT
    # --------------------------------------------------------

    report = []

    report.append("MAS + VERBIO BASELINE MODEL COMPARISON")
    report.append("=" * 75)

    report.append("\nMAS - BINARY CLASSIFICATION")
    report.append(f"Best model according to test Macro F1: {mas_best_name}")

    report.append("\nVerBIO - CONTINUOUS REGRESSION")
    report.append(f"Best model according to test MAE: {verbio_best_name}")

    report.append("\nMETHODOLOGICAL NOTES")
    report.append(
        "MAS and VerBIO are evaluated as separate prediction tasks."
    )
    report.append(
        "MAS uses binary stress labels, while VerBIO uses continuous "
        "Fused annotation scores."
    )
    report.append(
        "Classification and regression metrics must not be compared "
        "as if they measured the same task."
    )
    report.append(
        "The independent test sets are retained separately."
    )
    report.append(
        "Model selection and hyperparameter tuning should be performed "
        "using training data and cross-validation, not test results."
    )

    report_path = OUTPUT_DIR / "baseline_model_comparison_report.txt"

    report_path.write_text(
        "\n".join(report),
        encoding="utf-8"
    )

    print_table("BASELINE SUMMARY", summary)

    print("\nFiles saved:")
    print(summary_path)
    print(report_path)

    print("\nBaseline comparison completed.")


if __name__ == "__main__":
    main()
