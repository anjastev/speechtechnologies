
from pathlib import Path
from collections import Counter
import csv
import json
import os
import time

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "reports/paper/phase1"
OUT.mkdir(parents=True, exist_ok=True)

EXCLUDED = {
    ".venv",
    "venv",
    ".git",
    ".idea",
    "__pycache__",
    ".cache",
    "node_modules",
    ".venv-multimodal",
    ".pytest_cache",
    ".mypy_cache"
}

files = []
extensions = Counter()
directories = Counter()
directory_sizes = Counter()
errors = []

start_time = time.perf_counter()
total_size = 0
scanned = 0


def handle_walk_error(error):
    errors.append(str(error))


def iter_project_files():

    for folder, dirs, filenames in os.walk(
        ROOT,
        onerror=handle_walk_error,
        followlinks=False
    ):

        current_folder = Path(folder)

        # Skip unnecessary directories before entering them.
        dirs[:] = sorted([
            d for d in dirs
            if d not in EXCLUDED
            and current_folder / d != OUT
            and not (current_folder / d).is_symlink()
        ])

        for filename in filenames:
            yield current_folder / filename


print("=" * 75)
print("PROJECT INVENTORY - PHASE 1")
print("=" * 75)

print("Project:", ROOT)
print("Output:", OUT)
print("\nScanning project files...")
print("Progress is displayed every 500 files.\n", flush=True)


for path in iter_project_files():

    try:

        if path.is_symlink():
            continue

        relative = path.relative_to(ROOT)

        size = path.stat().st_size
        extension = path.suffix.lower() or "no_extension"

        directory = (
            relative.parts[0]
            if len(relative.parts) > 1
            else "[root]"
        )

        files.append({
            "path": relative.as_posix(),
            "extension": extension,
            "size_bytes": size,
            "size_mb": round(size / 1024**2, 4),
            "empty": size == 0
        })

        extensions[extension] += 1
        directories[directory] += 1
        directory_sizes[directory] += size

        scanned += 1
        total_size += size

        if scanned == 1 or scanned % 500 == 0:

            elapsed = time.perf_counter() - start_time
            speed = scanned / max(elapsed, 0.001)

            print(
                f"Scanned: {scanned:,} files | "
                f"Size: {total_size / 1024**3:.2f} GB | "
                f"Elapsed: {elapsed:.1f}s | "
                f"Speed: {speed:.0f} files/s",
                flush=True
            )

            print(
                f"Current folder: "
                f"{path.parent.relative_to(ROOT)}",
                flush=True
            )

    except OSError as e:

        errors.append(f"{path}: {e}")
        continue


print("\nScanning completed.", flush=True)
print("Sorting inventory...", flush=True)

files.sort(key=lambda x: x["path"])


# ==========================================================
# SAVE CSV INVENTORY
# ==========================================================

csv_path = OUT / "project_inventory.csv"

print("\nSaving CSV inventory...", flush=True)

with open(
    csv_path,
    "w",
    newline="",
    encoding="utf-8-sig"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "path",
            "extension",
            "size_bytes",
            "size_mb",
            "empty"
        ]
    )

    writer.writeheader()
    writer.writerows(files)


# ==========================================================
# CREATE SUMMARY
# ==========================================================

elapsed = time.perf_counter() - start_time

summary = {
    "project": ROOT.name,
    "project_path": str(ROOT),
    "total_files": len(files),
    "total_size_gb": round(total_size / 1024**3, 3),

    "extensions": dict(extensions),

    "directories": dict(directories),

    "directory_sizes_mb": {
        name: round(size / 1024**2, 2)
        for name, size in directory_sizes.items()
    },

    "empty_files": [
        item["path"]
        for item in files
        if item["empty"]
    ],

    "excluded_directories": sorted(EXCLUDED),

    "scan_duration_seconds": round(elapsed, 2),

    "error_count": len(errors),

    "errors": errors
}


# ==========================================================
# SAVE JSON SUMMARY
# ==========================================================

json_path = OUT / "project_inventory_summary.json"

print("Saving JSON summary...", flush=True)

with open(
    json_path,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        summary,
        f,
        indent=4,
        ensure_ascii=False
    )


# ==========================================================
# PRINT FINAL RESULTS
# ==========================================================

print("\n" + "=" * 75)
print("PROJECT INVENTORY - FINAL RESULTS")
print("=" * 75)

print(f"Project: {ROOT.name}")
print(f"Total files: {summary['total_files']:,}")
print(f"Total size: {summary['total_size_gb']:.3f} GB")
print(f"Empty files: {len(summary['empty_files']):,}")
print(f"Errors: {len(errors)}")

print("\n" + "-" * 75)
print("DIRECTORY SUMMARY")
print("-" * 75)

for name, count in directories.most_common():

    size_mb = directory_sizes[name] / 1024**2

    print(
        f"{name:<25} | "
        f"{count:>10,} files | "
        f"{size_mb:>12,.2f} MB"
    )


print("\n" + "-" * 75)
print("FILE TYPES")
print("-" * 75)

for extension, count in extensions.most_common():

    print(f"{extension:<20}: {count:>10,}")


print("\n" + "-" * 75)
print("EMPTY FILES")
print("-" * 75)

if summary["empty_files"]:

    for filename in summary["empty_files"][:30]:
        print(filename)

    if len(summary["empty_files"]) > 30:
        print(
            f"... and "
            f"{len(summary['empty_files']) - 30} more."
        )

else:
    print("No empty files found.")


print("\n" + "-" * 75)
print("SCAN ERRORS")
print("-" * 75)

if errors:

    for error in errors[:20]:
        print(error)

else:
    print("No scan errors.")


total_elapsed = time.perf_counter() - start_time

minutes = int(total_elapsed // 60)
seconds = total_elapsed % 60

print("\n" + "=" * 75)
print("GENERATED REPORTS")
print("=" * 75)

print(csv_path)
print(json_path)

print(
    f"\nTotal execution time: "
    f"{minutes}m {seconds:.2f}s"
)

if errors:
    print("\nSTATUS: COMPLETED WITH WARNINGS")
else:
    print("\nSTATUS: COMPLETED SUCCESSFULLY")

print("=" * 75)
