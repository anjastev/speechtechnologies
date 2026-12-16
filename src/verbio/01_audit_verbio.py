
from pathlib import Path
import pandas as pd
import json
from datetime import datetime

ROOT = Path("data/raw/VerBIO")
REPORT_DIR = Path("reports/verbio")

AUDIO_EXTENSIONS = {
    ".wav", ".flac", ".mp3", ".m4a", ".ogg"
}

TABLE_EXTENSIONS = {
    ".csv", ".xlsx", ".xls"
}

REPORT_DIR.mkdir(parents=True, exist_ok=True)


def read_table(path):
    try:
        if path.suffix.lower() == ".csv":
            for encoding in ["utf-8-sig", "utf-8", "latin1"]:
                try:
                    return pd.read_csv(
                        path,
                        encoding=encoding,
                        sep=None,
                        engine="python"
                    )
                except Exception:
                    pass

        if path.suffix.lower() in [".xlsx", ".xls"]:
            return pd.read_excel(path)

    except Exception as error:
        print(f"Could not read {path}: {error}")

    return None


def main():
    if not ROOT.exists():
        raise FileNotFoundError(
            f"VerBIO folder not found: {ROOT.resolve()}"
        )

    print("Scanning VerBIO files...", flush=True)

    files = []

    for i, path in enumerate(ROOT.rglob("*"), start=1):
        if path.is_file():
            files.append(path)

        if i % 500 == 0:
            print(f"Scanned {i} filesystem entries...", flush=True)

    files.sort()

    print(f"Found {len(files)} files. Inspecting audio and tables...", flush=True)
    audio_files = [
        p for p in files
        if p.suffix.lower() in AUDIO_EXTENSIONS
    ]

    table_files = [
        p for p in files
        if p.suffix.lower() in TABLE_EXTENSIONS
    ]

    lines = []

    lines.append("VERBIO DATASET AUDIT")
    lines.append("=" * 80)
    lines.append(f"Date: {datetime.now()}")
    lines.append(f"Root: {ROOT.resolve()}")
    lines.append(f"Total files: {len(files)}")
    lines.append(f"Audio files: {len(audio_files)}")
    lines.append(f"Table files: {len(table_files)}")

    lines.append("\nFOLDER STRUCTURE")
    lines.append("-" * 80)

    for path in sorted(ROOT.rglob("*")):
        relative = path.relative_to(ROOT)

        if path.is_dir():
            lines.append(f"[DIR] {relative}")
        else:
            lines.append(
                f"[FILE] {relative} "
                f"({path.stat().st_size:,} bytes)"
            )

    lines.append("\nAUDIO FILES")
    lines.append("-" * 80)

    for path in audio_files[:100]:
        lines.append(str(path.relative_to(ROOT)))

    if len(audio_files) > 100:
        lines.append(
            f"... {len(audio_files) - 100} additional audio files"
        )

    lines.append("\nTABLE INSPECTION")
    lines.append("-" * 80)

    table_summary = []

    for index, path in enumerate(table_files, start=1):
        print(
            f"Inspecting table {index}/{len(table_files)}: {path.name}",
            flush=True
        )

        df = read_table(path)

        lines.append(f"\nFILE: {path.relative_to(ROOT)}")

        if df is None:
            lines.append("Could not read file.")
            continue

        lines.append(f"Shape: {df.shape}")
        lines.append(f"Columns: {list(df.columns)}")
        lines.append("\nFirst 5 rows:")
        lines.append(df.head().to_string(index=False))

        table_summary.append({
            "file": str(path.relative_to(ROOT)),
            "rows": int(df.shape[0]),
            "columns": list(df.columns)
        })

    report = "\n".join(lines)

    report_path = REPORT_DIR / "verbio_audit.txt"
    report_path.write_text(report, encoding="utf-8")

    summary = {
        "root": str(ROOT.resolve()),
        "total_files": len(files),
        "audio_files": len(audio_files),
        "table_files": len(table_files),
        "tables": table_summary
    }

    summary_path = REPORT_DIR / "verbio_audit.json"

    summary_path.write_text(
        json.dumps(summary, indent=4, ensure_ascii=False),
        encoding="utf-8"
    )

    print(report)
    print("\nAudit completed.")
    print(f"Report saved: {report_path}")
    print(f"Summary saved: {summary_path}")


if __name__ == "__main__":
    main()
