
import pandas as pd
import numpy as np
import soundfile as sf

from pathlib import Path


# ============================================================
# 1. PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[3]

TEST_PATH = (
    ROOT / "data" / "processed" / "MAS"
    / "mas_test_group_split.csv"
)

PREDICTIONS_PATH = (
    ROOT / "reports" / "mas" / "phase7"
    / "random_forest_test_predictions.csv"
)

AUDIO_DIR = ROOT / "data" / "raw" / "MAS" / "clips"

OUTPUT_DIR = (
    ROOT / "reports" / "mas" / "phase7"
    / "audio_review"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


TARGET_VIDEOS = [
    "Who_Broke_Your_Heart_Keep_it_100_Cut",
    "100_People_Tell_Us_If_Theyve_Ever_Seen_A_Ghost_Keep_it_100_Cut",
    "Recovering_Drug_Addict_and_Sex_Worker-Izzy",
    "Transgender_Man_interview-Itali",
]


# ============================================================
# 2. LOAD DATA
# ============================================================

print("=" * 70)
print("MAS - EXPORTING MISCLASSIFIED AUDIO WINDOWS")
print("=" * 70)

test_df = pd.read_csv(TEST_PATH, low_memory=False)
pred_df = pd.read_csv(PREDICTIONS_PATH, low_memory=False)

keys = ["filename", "source_video", "window_index"]

for col in keys + ["target", "start_sec", "end_sec"]:
    if col not in test_df.columns:
        raise ValueError(f"Missing test column: {col}")

for col in keys + [
    "actual_label",
    "predicted_label",
    "correct",
    "error_type",
    "stress_probability"
]:
    if col not in pred_df.columns:
        raise ValueError(f"Missing prediction column: {col}")

if test_df.duplicated(keys).any():
    raise ValueError("Duplicate test window identifiers.")

if pred_df.duplicated(keys).any():
    raise ValueError("Duplicate prediction identifiers.")

df = test_df.merge(
    pred_df,
    on=keys,
    how="inner",
    suffixes=("_test", "_prediction"),
    validate="one_to_one"
)

if len(df) != len(test_df) or len(df) != len(pred_df):
    raise ValueError("Test and prediction records do not match.")

if not (
    df["target"].astype(str)
    == df["actual_label"].astype(str)
).all():
    raise ValueError("Actual labels do not match test labels.")

# Keep only the selected videos.
df = df[df["source_video"].isin(TARGET_VIDEOS)].copy()

# Keep only incorrectly classified windows.
errors = df[df["correct"].astype(bool) == False].copy()

print("Selected videos:", len(TARGET_VIDEOS))
print("Windows in selected videos:", len(df))
print("Misclassified windows:", len(errors))


# ============================================================
# 3. EXPORT AUDIO
# ============================================================

manifest_rows = []
missing_audio = []
failed_audio = []

for _, row in errors.iterrows():

    filename = str(row["filename"])
    video = str(row["source_video"])

    start_sec = float(row["start_sec_test"])
    end_sec = float(row["end_sec_test"])

    if end_sec <= start_sec:
        failed_audio.append({
            "filename": filename,
            "reason": "Invalid time interval"
        })
        continue

    audio_path = AUDIO_DIR / filename

    if not audio_path.is_file():
        missing_audio.append(filename)
        print("[MISSING]", filename)
        continue

    try:
        audio, sample_rate = sf.read(
            audio_path,
            dtype="float32"
        )

        if audio.ndim == 2:
            audio = np.mean(audio, axis=1)

        start_sample = int(round(start_sec * sample_rate))
        end_sample = int(round(end_sec * sample_rate))

        if start_sample < 0 or end_sample > len(audio):
            failed_audio.append({
                "filename": filename,
                "reason": "Window exceeds audio duration"
            })
            continue

        segment = audio[start_sample:end_sample]

        if len(segment) == 0:
            failed_audio.append({
                "filename": filename,
                "reason": "Empty audio segment"
            })
            continue

        # Include the original recording name to prevent overwriting.
        original_stem = Path(filename).stem

        safe_video = "".join(
            c if c.isalnum() or c in "-_" else "_"
            for c in video
        )

        output_name = (
            f"{safe_video}"
            f"__{original_stem}"
            f"__window_{int(row['window_index']):02d}"
            f"__{row['error_type']}.wav"
        )

        output_path = OUTPUT_DIR / output_name

        # Prevent accidental overwriting.
        if output_path.exists():
            raise FileExistsError(
                f"Output file already exists: {output_name}"
            )

        sf.write(
            output_path,
            segment,
            sample_rate
        )

        duration = len(segment) / sample_rate

        manifest_rows.append({
            "source_video": video,
            "original_audio": filename,
            "window_index": int(row["window_index"]),
            "start_sec": start_sec,
            "end_sec": end_sec,
            "duration_sec": duration,
            "actual_label": row["actual_label"],
            "predicted_label": row["predicted_label"],
            "error_type": row["error_type"],
            "stress_probability": float(row["stress_probability"]),
            "sample_rate": sample_rate,
            "exported_audio": output_name,
            "exported_path": str(output_path)
        })

        print(
            f"[EXPORTED] {output_name} "
            f"({duration:.2f}s)"
        )

    except Exception as exc:
        failed_audio.append({
            "filename": filename,
            "reason": str(exc)
        })


# ============================================================
# 4. SAVE MANIFEST AND ERROR REPORTS
# ============================================================

manifest = pd.DataFrame(manifest_rows)

manifest_path = OUTPUT_DIR / "audio_review_manifest.csv"

manifest.to_csv(
    manifest_path,
    index=False
)

pd.DataFrame(
    missing_audio,
    columns=["filename"]
).to_csv(
    OUTPUT_DIR / "missing_audio_files.csv",
    index=False
)

pd.DataFrame(
    failed_audio,
    columns=["filename", "reason"]
).to_csv(
    OUTPUT_DIR / "failed_audio_exports.csv",
    index=False
)


# ============================================================
# 5. SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("EXPORT SUMMARY")
print("=" * 70)

print("Selected error windows:", len(errors))
print("Successfully exported:", len(manifest))
print("Missing audio files:", len(missing_audio))
print("Failed exports:", len(failed_audio))

if not manifest.empty:

    print(
        "Unique exported filenames:",
        manifest["exported_audio"].nunique()
    )

    if manifest["exported_audio"].nunique() != len(manifest):
        raise ValueError("Duplicate exported filenames detected.")

    summary = (
        manifest
        .groupby("source_video")
        .agg(
            exported_windows=("exported_audio", "count"),
            false_positives=(
                "error_type",
                lambda x: (x == "false_positive").sum()
            ),
            false_negatives=(
                "error_type",
                lambda x: (x == "false_negative").sum()
            )
        )
        .reset_index()
    )

    print("\nExported windows by video:")
    print(summary.to_string(index=False))

    summary.to_csv(
        OUTPUT_DIR / "audio_review_summary.csv",
        index=False
    )

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nManifest:")
print(manifest_path)

print("\nAudio export completed.")
