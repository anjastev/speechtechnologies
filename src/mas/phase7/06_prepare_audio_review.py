
import pandas as pd

from pathlib import Path


# ============================================================
# 1. PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[3]

REVIEW_DIR = (
    ROOT / "reports" / "mas" / "phase7"
    / "audio_review"
)

MANIFEST_PATH = REVIEW_DIR / "audio_review_manifest.csv"

OUTPUT_PATH = (
    REVIEW_DIR / "audio_review_checklist.csv"
)


# ============================================================
# 2. LOAD MANIFEST
# ============================================================

print("=" * 70)
print("MAS - PREPARING AUDIO REVIEW CHECKLIST")
print("=" * 70)

if not MANIFEST_PATH.is_file():
    raise FileNotFoundError(
        f"Manifest not found: {MANIFEST_PATH}\n"
        "Run Script 05 first."
    )

df = pd.read_csv(MANIFEST_PATH)

if df.empty:
    raise ValueError("The audio review manifest is empty.")

required_columns = [
    "source_video",
    "original_audio",
    "window_index",
    "start_sec",
    "end_sec",
    "actual_label",
    "predicted_label",
    "error_type",
    "stress_probability",
    "exported_audio",
    "exported_path"
]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(f"Missing column: {column}")


# ============================================================
# 3. CREATE REVIEW CHECKLIST
# ============================================================

df = df.sort_values(
    ["error_type", "source_video", "original_audio", "window_index"]
).reset_index(drop=True)

df.insert(
    0,
    "review_id",
    range(1, len(df) + 1)
)

# Empty columns for manual listening observations.
df["listened"] = "No"
df["perceived_stress"] = ""
df["speech_characteristics"] = ""
df["audio_quality"] = ""
df["label_assessment"] = ""
df["review_notes"] = ""

# Human review must be completed manually.
df["review_status"] = "Pending"


# ============================================================
# 4. ADD INTERPRETATION GUIDE
# ============================================================

guide = {
    "false_positive": (
        "Actual No Stress, predicted Stress. "
        "Check whether the speech actually sounds stressed."
    ),
    "false_negative": (
        "Actual Stress, predicted No Stress. "
        "Check whether the speech actually sounds stressed."
    )
}

df["listening_instruction"] = (
    df["error_type"].map(guide)
)


# ============================================================
# 5. SAVE CHECKLIST
# ============================================================

df.to_csv(
    OUTPUT_PATH,
    index=False
)


# ============================================================
# 6. SUMMARY
# ============================================================

print("Total audio fragments:", len(df))

print("\nErrors by type:")
print(df["error_type"].value_counts().to_string())

print("\nErrors by video:")
print(
    df.groupby("source_video")
    .size()
    .sort_values(ascending=False)
    .to_string()
)

print("\nChecklist saved:")
print(OUTPUT_PATH)

print("\nAudio directory:")
print(REVIEW_DIR)

print("\nAudio review checklist prepared successfully.")
