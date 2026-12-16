
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

VERBIO_ROOT = ROOT / "data" / "raw" / "VerBIO"
REPORT_DIR = ROOT / "reports" / "verbio"

ANNOTATION_COLUMNS = [
    "Time (s)", "R1", "R2", "R4", "R5", "Fused"
]

AUDIO_SUFFIX = "_AUDIO_PPT.wav"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# LOAD OFFICIAL PARTICIPANT SPLIT
# --------------------------------------------------

def load_participant_ids(file_path):
    df = pd.read_csv(file_path)

    # The first column contains the participant IDs.
    ids = df.iloc[:, 0].dropna().astype(str).str.strip()

    return set(ids)


train_ids = load_participant_ids(
    VERBIO_ROOT / "train_pid_annotation.csv"
)

test_ids = load_participant_ids(
    VERBIO_ROOT / "test_pid_annotation.csv"
)

if train_ids.intersection(test_ids):
    raise ValueError("Participant overlap detected between Train and Test!")

print(f"Train participants: {len(train_ids)}")
print(f"Test participants: {len(test_ids)}")


# --------------------------------------------------
# LOAD MATCHED ANNOTATION-AUDIO PAIRS
# --------------------------------------------------

records = []
recording_data = []

annotation_files = sorted(
    VERBIO_ROOT.rglob("*_annotation.csv")
)

for annotation_file in annotation_files:

    session = annotation_file.parent.parent.name
    participant = annotation_file.name.split("_")[1]

    audio_file = (
        VERBIO_ROOT
        / session
        / "Audio"
        / f"{session}_{participant}{AUDIO_SUFFIX}"
    )

    # Use only recordings with matching audio.
    if not audio_file.exists():
        continue

    if participant in train_ids:
        split = "train"
    elif participant in test_ids:
        split = "test"
    else:
        print(f"WARNING: Participant not found in split: {participant}")
        continue

    df = pd.read_csv(annotation_file)

    missing_columns = [
        col for col in ANNOTATION_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        print(
            f"Skipping {annotation_file.name}: "
            f"missing columns {missing_columns}"
        )
        continue

    df = df[ANNOTATION_COLUMNS].copy()

    # Convert values to numeric.
    for column in ANNOTATION_COLUMNS:
        df[column] = pd.to_numeric(
            df[column], errors="coerce"
        )

    df = df.dropna(subset=["Time (s)", "Fused"])

    df["session"] = session
    df["participant"] = participant
    df["split"] = split
    df["annotation_file"] = annotation_file.name

    recording_data.append(df)

    records.append({
        "session": session,
        "participant": participant,
        "split": split,
        "annotation_file": annotation_file.name,
        "rows": len(df),
        "fused_mean": df["Fused"].mean(),
        "fused_std": df["Fused"].std(),
        "fused_min": df["Fused"].min(),
        "fused_max": df["Fused"].max()
    })


if not recording_data:
    raise RuntimeError("No matched annotation-audio pairs were loaded.")

data = pd.concat(recording_data, ignore_index=True)
recordings = pd.DataFrame(records)

print("\nLoaded recordings:", len(recordings))
print("Annotation rows:", len(data))
print("\nRecordings by split:")
print(recordings["split"].value_counts())


# --------------------------------------------------
# 1. DISTRIBUTION OF FUSED VALUES
# --------------------------------------------------

plt.figure(figsize=(9, 5))

plt.hist(
    data["Fused"],
    bins=30,
    edgecolor="black"
)

plt.xlabel("Fused stress score")
plt.ylabel("Frequency")
plt.title("Distribution of VerBIO Fused Stress Scores")
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig(
    REPORT_DIR / "verbio_fused_distribution.png",
    dpi=300
)
plt.close()


# --------------------------------------------------
# 2. TRAIN VS TEST DISTRIBUTION
# --------------------------------------------------

plt.figure(figsize=(8, 5))

train_values = data.loc[
    data["split"] == "train", "Fused"
]

test_values = data.loc[
    data["split"] == "test", "Fused"
]

plt.boxplot(
    [train_values, test_values],
    tick_labels=["Train", "Test"]
)

plt.ylabel("Fused stress score")
plt.title("VerBIO Fused Scores: Train vs Test")
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig(
    REPORT_DIR / "verbio_train_test_distribution.png",
    dpi=300
)
plt.close()


# --------------------------------------------------
# 3. MEAN FUSED SCORE PER SESSION
# --------------------------------------------------

session_order = sorted(recordings["session"].unique())

session_means = (
    recordings.groupby("session")["fused_mean"]
    .mean()
    .reindex(session_order)
)

plt.figure(figsize=(10, 5))

plt.bar(
    session_means.index,
    session_means.values,
    edgecolor="black"
)

plt.xlabel("Session")
plt.ylabel("Mean Fused score")
plt.title("Average Fused Stress Score per Session")
plt.xticks(rotation=45)
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig(
    REPORT_DIR / "verbio_session_means.png",
    dpi=300
)
plt.close()


# --------------------------------------------------
# 4. FUSED SCORE OVER TIME
# --------------------------------------------------

# Select up to four recordings in a reproducible way.
selected = (
    recordings.sort_values(
        ["session", "participant"]
    )
    .groupby("session", group_keys=False)
    .head(1)
    .head(4)
)

fig, axes = plt.subplots(
    len(selected),
    1,
    figsize=(12, 3.5 * len(selected)),
    squeeze=False
)

for ax, (_, recording) in zip(axes.flatten(), selected.iterrows()):

    subset = data[
        (data["session"] == recording["session"])
        & (data["participant"] == recording["participant"])
    ].sort_values("Time (s)")

    ax.plot(
        subset["Time (s)"],
        subset["Fused"],
        linewidth=1
    )

    ax.set_title(
        f'{recording["session"]} - '
        f'{recording["participant"]} '
        f'({recording["split"]})'
    )

    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Fused stress score")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)

plt.suptitle(
    "VerBIO: Fused Stress Scores over Time",
    fontsize=14
)

plt.tight_layout()
plt.savefig(
    REPORT_DIR / "verbio_fused_over_time.png",
    dpi=300
)
plt.close()


# --------------------------------------------------
# 5. SAVE NUMERICAL SUMMARY
# --------------------------------------------------

summary = data.groupby("split")["Fused"].agg(
    ["count", "mean", "std", "min", "median", "max"]
)

session_summary = recordings.groupby("session")[
    "fused_mean"
].agg(["count", "mean", "std", "min", "max"])

recordings.to_csv(
    REPORT_DIR / "verbio_recording_fused_summary.csv",
    index=False
)

summary.to_csv(
    REPORT_DIR / "verbio_train_test_fused_summary.csv"
)

session_summary.to_csv(
    REPORT_DIR / "verbio_session_fused_summary.csv"
)


# --------------------------------------------------
# FINISHED
# --------------------------------------------------

print("\nTRAIN / TEST FUSED SUMMARY")
print(summary.round(4))

print("\nSESSION FUSED SUMMARY")
print(session_summary.round(4))

print("\nAnalysis completed.")
print(f"Charts and reports saved in: {REPORT_DIR}")
