
from pathlib import Path
import warnings
import traceback

import librosa
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=UserWarning)

# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

MATCHING_FILE = (
    ROOT / "reports" / "iemocap" /
    "iemocap_audio_matching.csv"
)

ANNOTATION_FILE = (
    ROOT / "reports" / "iemocap" /
    "iemocap_annotations.csv"
)

OUTPUT_DIR = ROOT / "data" / "processed" / "IEMOCAP"
REPORT_DIR = ROOT / "reports" / "iemocap"

OUTPUT_FILE = OUTPUT_DIR / "iemocap_utterance_features.csv"
REPORT_FILE = REPORT_DIR / "iemocap_feature_extraction_report.txt"

SAMPLE_RATE = 16000

N_MFCC = 13
N_CHROMA = 12

N_FFT = 1024
HOP_LENGTH = 256
FRAME_LENGTH = 1024

F0_MIN = 65
F0_MAX = 400

CHECKPOINT_EVERY = 25

# None = process all utterances.
# For a small test, temporarily set to 5.
MAX_UTTERANCES = None


# ============================================================
# FEATURE EXTRACTION
# Same 63 features and parameters as MAS / VerBIO.
# Extracted from the complete IEMOCAP utterance.
# ============================================================

def extract_features(audio):
    features = {}

    if len(audio) < FRAME_LENGTH:
        raise ValueError("Audio is too short for feature extraction.")

    # MFCC: 13 coefficients * mean/std = 26
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=SAMPLE_RATE,
        n_mfcc=N_MFCC,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH
    )

    for i in range(N_MFCC):
        features[f"mfcc_{i + 1}_mean"] = float(np.mean(mfcc[i]))
        features[f"mfcc_{i + 1}_std"] = float(np.std(mfcc[i]))

    # Chroma: 12 bins * mean/std = 24
    chroma = librosa.feature.chroma_stft(
        y=audio,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH
    )

    for i in range(N_CHROMA):
        features[f"chroma_{i + 1}_mean"] = float(np.mean(chroma[i]))
        features[f"chroma_{i + 1}_std"] = float(np.std(chroma[i]))

    # Zero Crossing Rate: 2
    zcr = librosa.feature.zero_crossing_rate(
        y=audio,
        frame_length=FRAME_LENGTH,
        hop_length=HOP_LENGTH
    )

    features["zcr_mean"] = float(np.mean(zcr))
    features["zcr_std"] = float(np.std(zcr))

    # RMS: 2
    rms = librosa.feature.rms(
        y=audio,
        frame_length=FRAME_LENGTH,
        hop_length=HOP_LENGTH
    )

    features["rms_mean"] = float(np.mean(rms))
    features["rms_std"] = float(np.std(rms))

    # Spectral Centroid: 2
    centroid = librosa.feature.spectral_centroid(
        y=audio,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH
    )

    features["centroid_mean"] = float(np.mean(centroid))
    features["centroid_std"] = float(np.std(centroid))

    # Spectral Bandwidth: 2
    bandwidth = librosa.feature.spectral_bandwidth(
        y=audio,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH
    )

    features["bandwidth_mean"] = float(np.mean(bandwidth))
    features["bandwidth_std"] = float(np.std(bandwidth))

    # Spectral Rolloff: 2
    rolloff = librosa.feature.spectral_rolloff(
        y=audio,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH
    )

    features["rolloff_mean"] = float(np.mean(rolloff))
    features["rolloff_std"] = float(np.std(rolloff))

    # Fundamental Frequency using pYIN: 3
    f0, voiced_flag, voiced_probs = librosa.pyin(
        audio,
        fmin=F0_MIN,
        fmax=F0_MAX,
        sr=SAMPLE_RATE,
        frame_length=FRAME_LENGTH,
        hop_length=HOP_LENGTH
    )

    valid_f0 = f0[np.isfinite(f0)]

    if len(valid_f0) > 0:
        features["f0_median"] = float(np.median(valid_f0))
        features["f0_std"] = float(np.std(valid_f0))
    else:
        features["f0_median"] = 0.0
        features["f0_std"] = 0.0

    features["voiced_ratio"] = float(np.mean(voiced_flag))

    # Replace invalid values
    for key, value in features.items():
        if not np.isfinite(value):
            features[key] = 0.0

    if len(features) != 63:
        raise ValueError(
            f"Expected 63 features, extracted {len(features)}"
        )

    return features


# ============================================================
# CHECKPOINT
# ============================================================

def save_checkpoint(rows):
    if not rows:
        return

    new_df = pd.DataFrame(rows)

    if OUTPUT_FILE.exists():
        old_df = pd.read_csv(OUTPUT_FILE)

        combined = pd.concat(
            [old_df, new_df],
            ignore_index=True
        )
    else:
        combined = new_df

    combined = combined.drop_duplicates(
        subset=["session", "turn_id"],
        keep="last"
    )

    combined.to_csv(OUTPUT_FILE, index=False)


# ============================================================
# MAIN
# ============================================================

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    if not MATCHING_FILE.exists():
        raise FileNotFoundError(
            f"Matching file not found: {MATCHING_FILE}"
        )

    if not ANNOTATION_FILE.exists():
        raise FileNotFoundError(
            f"Annotation file not found: {ANNOTATION_FILE}"
        )

    print("=" * 70)
    print("IEMOCAP UTTERANCE FEATURE EXTRACTION")
    print("=" * 70)

    matching = pd.read_csv(MATCHING_FILE)
    annotations = pd.read_csv(ANNOTATION_FILE)

    required_matching = {
        "session", "dialog", "turn_id",
        "audio_path", "actual_duration",
        "emotion", "start", "end"
    }

    required_annotations = {
        "session", "turn_id",
        "valence", "arousal", "dominance",
        "dialog_type"
    }

    missing_matching = required_matching - set(matching.columns)
    missing_annotations = required_annotations - set(annotations.columns)

    if missing_matching:
        raise ValueError(
            f"Matching file missing columns: {missing_matching}"
        )

    if missing_annotations:
        raise ValueError(
            f"Annotation file missing columns: {missing_annotations}"
        )

    # Normalize join keys
    for df in [matching, annotations]:
        df["session"] = df["session"].astype(str).str.strip()
        df["turn_id"] = df["turn_id"].astype(str).str.strip()

    if matching.duplicated(["session", "turn_id"]).any():
        raise ValueError(
            "Duplicate session/turn_id keys in audio matching file."
        )

    if annotations.duplicated(["session", "turn_id"]).any():
        raise ValueError(
            "Duplicate session/turn_id keys in annotations file."
        )

    # Attach only VAD and dialog_type from annotations.
    # Emotion, start and end are already in matching.
    annotation_columns = [
        "session",
        "turn_id",
        "valence",
        "arousal",
        "dominance",
        "dialog_type"
    ]

    annotations_for_merge = annotations[annotation_columns].copy()

    data = matching.merge(
        annotations_for_merge,
        on=["session", "turn_id"],
        how="inner",
        validate="one_to_one"
    )

    print(f"Audio matching records: {len(matching)}")
    print(f"Annotation records: {len(annotations)}")
    print(f"Matched annotated utterances: {len(data)}")

    if len(data) != len(matching):
        print(
            f"WARNING: {len(matching) - len(data)} "
            "matching records did not find annotations."
        )

    data["audio_path"] = data["audio_path"].astype(str)

    if MAX_UTTERANCES is not None:
        data = data.head(MAX_UTTERANCES).copy()

    print(f"Utterances selected for extraction: {len(data)}")
    print("Expected audio features: 63")
    print(f"Output: {OUTPUT_FILE}")

    # Resume support
    completed_keys = set()

    if OUTPUT_FILE.exists():
        existing = pd.read_csv(OUTPUT_FILE)

        required_keys = {"session", "turn_id"}

        if not required_keys.issubset(existing.columns):
            raise ValueError(
                "Existing output has an unexpected structure. "
                "Rename or delete it before starting."
            )

        completed_keys = set(
            zip(
                existing["session"].astype(str),
                existing["turn_id"].astype(str)
            )
        )

        print(f"Existing utterances for resume: {len(completed_keys)}")

    new_rows = []
    failed_records = []
    missing_audio = 0
    processed = 0

    for index, row in enumerate(data.to_dict("records"), start=1):
        session = row["session"]
        turn_id = row["turn_id"]

        key = (session, turn_id)

        if key in completed_keys:
            continue

        audio_path = Path(row["audio_path"])

        print(
            f"\n[{index}/{len(data)}] "
            f"{session} | {turn_id}"
        )

        if not audio_path.exists():
            missing_audio += 1
            failed_records.append(
                f"{session},{turn_id},Audio file not found: {audio_path}"
            )
            print("[MISSING AUDIO]")
            continue

        try:
            audio, sr = librosa.load(
                audio_path,
                sr=SAMPLE_RATE,
                mono=True
            )

            if audio.size == 0:
                raise ValueError("Empty audio.")

            duration = len(audio) / SAMPLE_RATE

            features = extract_features(audio)

            output_row = {
                "session": session,
                "dialog": row["dialog"],
                "turn_id": turn_id,
                "emotion": row["emotion"],
                "valence": float(row["valence"]),
                "arousal": float(row["arousal"]),
                "dominance": float(row["dominance"]),
                "dialog_type": row["dialog_type"],
                "start_sec": float(row["start"]),
                "end_sec": float(row["end"]),
                "duration": duration,
                "sample_rate": SAMPLE_RATE,
                "audio_path": str(audio_path)
            }

            output_row.update(features)

            new_rows.append(output_row)
            completed_keys.add(key)
            processed += 1

            print(
                f"Duration: {duration:.2f}s | "
                f"Features: {len(features)}"
            )

            if len(new_rows) >= CHECKPOINT_EVERY:
                save_checkpoint(new_rows)
                new_rows.clear()

        except Exception as error:
            failed_records.append(
                f"{session},{turn_id},{type(error).__name__}: {error}"
            )

            print(f"[ERROR] {error}")
            traceback.print_exc()

    save_checkpoint(new_rows)

    # ========================================================
    # FINAL VALIDATION
    # ========================================================

    if OUTPUT_FILE.exists():
        final_df = pd.read_csv(OUTPUT_FILE)

        metadata_columns = [
            "session", "dialog", "turn_id", "emotion",
            "valence", "arousal", "dominance",
            "dialog_type", "start_sec", "end_sec",
            "duration", "sample_rate", "audio_path"
        ]

        feature_columns = [
            col for col in final_df.columns
            if col not in metadata_columns
        ]

        if len(feature_columns) != 63:
            raise ValueError(
                f"Expected 63 features, found {len(feature_columns)}"
            )

        if final_df.duplicated(["session", "turn_id"]).any():
            raise ValueError("Duplicate utterances in final output.")

        numeric_columns = feature_columns + [
            "valence", "arousal", "dominance", "duration"
        ]

        numeric_data = final_df[numeric_columns].apply(
            pd.to_numeric,
            errors="coerce"
        )

        if not np.isfinite(numeric_data.to_numpy()).all():
            raise ValueError(
                "Non-finite values found in final feature dataset."
            )

        print("\n" + "=" * 70)
        print("IEMOCAP FEATURE EXTRACTION COMPLETED")
        print("=" * 70)
        print(f"Total utterances: {len(final_df)}")
        print(f"Feature columns: {len(feature_columns)}")
        print(f"Unique sessions: {final_df['session'].nunique()}")
        print(f"Unique utterances: {final_df['turn_id'].nunique()}")
        print(f"Processed this run: {processed}")
        print(f"Missing audio: {missing_audio}")
        print(f"Failed utterances: {len(failed_records)}")
        print(f"Output: {OUTPUT_FILE}")

        print("\nEmotion distribution:")
        print(final_df["emotion"].value_counts().to_string())

    # ========================================================
    # REPORT
    # ========================================================

    report_lines = [
        "IEMOCAP UTTERANCE FEATURE EXTRACTION",
        "=" * 60,
        f"Matching records: {len(matching)}",
        f"Annotation records: {len(annotations)}",
        f"Selected records: {len(data)}",
        f"Processed this run: {processed}",
        f"Missing audio: {missing_audio}",
        f"Failed records: {len(failed_records)}",
        f"Output file: {OUTPUT_FILE}",
        "",
        "Important:",
        "Features were extracted from complete utterances.",
        "IEMOCAP utterances have variable durations.",
        "No padding or fixed 5-second segmentation was applied.",
        "IEMOCAP has emotion/VAD labels, not direct stress labels."
    ]

    report_lines.extend(["", "FAILED RECORDS:"])
    report_lines.extend(failed_records)

    REPORT_FILE.write_text(
        "\n".join(report_lines),
        encoding="utf-8"
    )

    print(f"\nReport saved: {REPORT_FILE}")


if __name__ == "__main__":
    main()
