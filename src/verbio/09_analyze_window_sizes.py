
from pathlib import Path
import wave

import numpy as np
import pandas as pd


# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

VERBIO_ROOT = ROOT / "data" / "raw" / "VerBIO"
REPORT_DIR = ROOT / "reports" / "verbio"

WINDOW_SIZES = [3, 5, 10]

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# HELPERS
# --------------------------------------------------

def load_participant_ids(file_path):
    df = pd.read_csv(file_path)
    return set(
        df.iloc[:, 0].dropna().astype(str).str.strip()
    )


def get_audio_duration(audio_path):
    """Read WAV duration without loading the audio signal."""
    with wave.open(str(audio_path), "rb") as wav:
        return wav.getnframes() / wav.getframerate()


def analyze_recording(annotation_file, train_ids, test_ids):
    session = annotation_file.parent.parent.name
    participant = annotation_file.name.split("_")[1]

    audio_file = (
        VERBIO_ROOT
        / session
        / "Audio"
        / f"{session}_{participant}_AUDIO_PPT.wav"
    )

    if not audio_file.exists():
        return []

    if participant in train_ids:
        split = "train"
    elif participant in test_ids:
        split = "test"
    else:
        print(f"WARNING: Unknown participant: {participant}")
        return []

    try:
        duration = get_audio_duration(audio_file)
    except Exception as exc:
        print(f"WARNING: Could not read {audio_file.name}: {exc}")
        return []

    df = pd.read_csv(annotation_file)

    if not {"Time (s)", "Fused"}.issubset(df.columns):
        print(f"WARNING: Missing required columns: {annotation_file.name}")
        return []

    df["Time (s)"] = pd.to_numeric(
        df["Time (s)"], errors="coerce"
    )
    df["Fused"] = pd.to_numeric(
        df["Fused"], errors="coerce"
    )

    df = (
        df.dropna(subset=["Time (s)", "Fused"])
        .sort_values("Time (s)")
        .drop_duplicates(subset=["Time (s)"])
    )

    if df.empty:
        return []

    times = df["Time (s)"].to_numpy(dtype=float)
    fused = df["Fused"].to_numpy(dtype=float)

    # Check whether annotation timestamps are approximately
    # one second apart.
    time_steps = np.diff(times)
    one_second_ratio = (
        np.isclose(time_steps, 1.0, atol=0.01).mean()
        if len(time_steps) else 0.0
    )

    # This analysis assumes that annotation time 0 corresponds
    # to the beginning of the audio recording.
    if not np.isclose(times[0], 0.0, atol=0.01):
        print(
            f"WARNING: {annotation_file.name} "
            f"starts at {times[0]:.3f}s, not 0s."
        )

    windows = []

    for window_size in WINDOW_SIZES:

        # Windows are anchored at audio time 0:
        # [0, W), [W, 2W), [2W, 3W), ...
        number_of_windows = int(duration // window_size)

        for window_index in range(number_of_windows):
            start = window_index * window_size
            end = start + window_size

            # Expected annotation timestamps for a complete window.
            expected_times = (
                start + np.arange(window_size, dtype=float)
            )

            mask = (
                (times >= start - 0.01)
                & (times < end - 0.01)
            )

            window_times = times[mask]
            window_fused = fused[mask]

            # Keep only windows with exactly one annotation
            # for every expected second.
            if len(window_times) != window_size:
                continue

            if not np.allclose(
                window_times,
                expected_times,
                atol=0.01
            ):
                continue

            windows.append({
                "session": session,
                "participant": participant,
                "split": split,
                "annotation_file": annotation_file.name,
                "audio_duration": duration,
                "window_size": window_size,
                "window_index": window_index,
                "start_sec": start,
                "end_sec": end,
                "fused_mean": float(np.mean(window_fused)),
                "fused_std": float(np.std(window_fused)),
                "fused_min": float(np.min(window_fused)),
                "fused_max": float(np.max(window_fused)),
                "annotation_points": len(window_fused),
                "one_second_step_ratio": one_second_ratio
            })

    return windows


# --------------------------------------------------
# LOAD OFFICIAL PARTICIPANT SPLIT
# --------------------------------------------------

train_ids = load_participant_ids(
    VERBIO_ROOT / "train_pid_annotation.csv"
)

test_ids = load_participant_ids(
    VERBIO_ROOT / "test_pid_annotation.csv"
)

if train_ids.intersection(test_ids):
    raise ValueError("Train/Test participant overlap detected!")

print(f"Train participants: {len(train_ids)}")
print(f"Test participants: {len(test_ids)}")


# --------------------------------------------------
# PROCESS RECORDINGS
# --------------------------------------------------

annotation_files = sorted(
    VERBIO_ROOT.rglob("*_annotation.csv")
)

all_windows = []

for index, annotation_file in enumerate(annotation_files, start=1):

    result = analyze_recording(
        annotation_file,
        train_ids,
        test_ids
    )

    all_windows.extend(result)

    if index % 25 == 0:
        print(
            f"Processed {index}/{len(annotation_files)} "
            f"annotation files..."
        )


if not all_windows:
    raise RuntimeError("No complete windows were generated.")

windows_df = pd.DataFrame(all_windows)


# --------------------------------------------------
# SUMMARY BY WINDOW SIZE
# --------------------------------------------------

summary = windows_df.groupby("window_size").agg(
    total_windows=("fused_mean", "count"),
    recordings=("annotation_file", "nunique"),
    participants=("participant", "nunique"),
    mean_fused=("fused_mean", "mean"),
    std_fused=("fused_mean", "std"),
    median_fused=("fused_mean", "median"),
    min_fused=("fused_mean", "min"),
    max_fused=("fused_mean", "max"),
    mean_within_window_std=("fused_std", "mean"),
    mean_annotation_points=("annotation_points", "mean")
).round(4)


# --------------------------------------------------
# SUMMARY BY SPLIT AND WINDOW SIZE
# --------------------------------------------------

split_summary = windows_df.groupby(
    ["window_size", "split"]
).agg(
    total_windows=("fused_mean", "count"),
    mean_fused=("fused_mean", "mean"),
    std_fused=("fused_mean", "std"),
    median_fused=("fused_mean", "median")
).round(4)


# --------------------------------------------------
# SUMMARY BY RECORDING
# --------------------------------------------------

recording_summary = windows_df.groupby(
    ["window_size", "session", "participant", "split"]
).agg(
    number_of_windows=("fused_mean", "count"),
    mean_fused=("fused_mean", "mean"),
    std_fused=("fused_mean", "std")
).reset_index().round(4)


# --------------------------------------------------
# SAVE REPORTS
# --------------------------------------------------

windows_path = (
    REPORT_DIR / "verbio_window_level_annotations.csv"
)

summary_path = (
    REPORT_DIR / "verbio_window_size_summary.csv"
)

split_path = (
    REPORT_DIR / "verbio_window_size_split_summary.csv"
)

recording_path = (
    REPORT_DIR / "verbio_window_recording_summary.csv"
)

windows_df.to_csv(windows_path, index=False)
summary.to_csv(summary_path)
split_summary.to_csv(split_path)
recording_summary.to_csv(recording_path, index=False)


# --------------------------------------------------
# PRINT RESULTS
# --------------------------------------------------

print("\n" + "=" * 65)
print("WINDOW SIZE COMPARISON")
print("=" * 65)

print(summary.to_string())

print("\nTRAIN / TEST COMPARISON")
print("-" * 65)
print(split_summary.to_string())

print("\nTOTAL GENERATED WINDOWS:")
print(len(windows_df))

print("\nWINDOWS PER SIZE:")
print(windows_df.groupby("window_size").size().to_string())

print("\nSAVED REPORTS:")
print(windows_path)
print(summary_path)
print(split_path)
print(recording_path)

print("\nAnalysis completed.")
