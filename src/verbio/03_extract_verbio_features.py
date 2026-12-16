
from pathlib import Path
import traceback

import numpy as np
import pandas as pd
import librosa


# --------------------------------------------------
# PATHS AND SETTINGS
# --------------------------------------------------

MANIFEST_PATH = Path("data/processed/VerBIO/verbio_manifest.csv")
OUTPUT_DIR = Path("data/processed/VerBIO")
REPORT_DIR = Path("reports/verbio")

OUTPUT_PATH = OUTPUT_DIR / "verbio_audio_features.csv"
ERRORS_PATH = REPORT_DIR / "verbio_feature_extraction_errors.csv"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

SAMPLE_RATE = 16000
N_MFCC = 13
N_CHROMA = 12

FRAME_LENGTH = 1024
HOP_LENGTH = 256

F0_MIN = 65
F0_MAX = 400

CHECKPOINT_EVERY = 5


# --------------------------------------------------
# HELPERS
# --------------------------------------------------

def safe_mean_std(values):
    """Return mean and standard deviation for a feature array."""

    values = np.asarray(values, dtype=np.float64).flatten()
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return 0.0, 0.0

    return float(np.mean(values)), float(np.std(values))


def add_mean_std(features, prefix, values):
    """Add mean and standard deviation to the feature dictionary."""

    mean_value, std_value = safe_mean_std(values)

    features[f"{prefix}_mean"] = mean_value
    features[f"{prefix}_std"] = std_value


# --------------------------------------------------
# FEATURE EXTRACTION
# --------------------------------------------------

def extract_features(audio_path):
    """
    Extract 63 audio features from one complete recording.

    The implementation follows the MAS feature-extraction setup:
    - 16 kHz mono audio
    - MFCC and Chroma statistics
    - Spectral and energy statistics
    - pYIN pitch statistics
    """

    y, sr = librosa.load(
        str(audio_path),
        sr=SAMPLE_RATE,
        mono=True
    )

    if len(y) == 0:
        raise ValueError("Audio file is empty.")

    features = {}

    # ----------------------------------------------
    # 1. MFCC: 13 coefficients x mean/std = 26
    # ----------------------------------------------

    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=N_MFCC,
        n_fft=FRAME_LENGTH,
        hop_length=HOP_LENGTH
    )

    for index in range(N_MFCC):
        add_mean_std(
            features,
            f"mfcc_{index + 1}",
            mfcc[index]
        )

    # ----------------------------------------------
    # 2. Chroma: 12 coefficients x mean/std = 24
    # ----------------------------------------------

    chroma = librosa.feature.chroma_stft(
        y=y,
        sr=sr,
        n_fft=FRAME_LENGTH,
        hop_length=HOP_LENGTH,
        n_chroma=N_CHROMA
    )

    for index in range(N_CHROMA):
        add_mean_std(
            features,
            f"chroma_{index + 1}",
            chroma[index]
        )

    # ----------------------------------------------
    # 3. Zero Crossing Rate
    # ----------------------------------------------

    zcr = librosa.feature.zero_crossing_rate(
        y,
        frame_length=FRAME_LENGTH,
        hop_length=HOP_LENGTH
    )

    add_mean_std(features, "zcr", zcr)

    # ----------------------------------------------
    # 4. RMS Energy
    # ----------------------------------------------

    rms = librosa.feature.rms(
        y=y,
        frame_length=FRAME_LENGTH,
        hop_length=HOP_LENGTH
    )

    add_mean_std(features, "rms", rms)

    # ----------------------------------------------
    # 5. Spectral Centroid
    # ----------------------------------------------

    centroid = librosa.feature.spectral_centroid(
        y=y,
        sr=sr,
        n_fft=FRAME_LENGTH,
        hop_length=HOP_LENGTH
    )

    add_mean_std(features, "spectral_centroid", centroid)

    # ----------------------------------------------
    # 6. Spectral Bandwidth
    # ----------------------------------------------

    bandwidth = librosa.feature.spectral_bandwidth(
        y=y,
        sr=sr,
        n_fft=FRAME_LENGTH,
        hop_length=HOP_LENGTH
    )

    add_mean_std(features, "spectral_bandwidth", bandwidth)

    # ----------------------------------------------
    # 7. Spectral Rolloff
    # ----------------------------------------------

    rolloff = librosa.feature.spectral_rolloff(
        y=y,
        sr=sr,
        n_fft=FRAME_LENGTH,
        hop_length=HOP_LENGTH
    )

    add_mean_std(features, "spectral_rolloff", rolloff)

    # ----------------------------------------------
    # 8. Fundamental Frequency (F0) using pYIN
    # ----------------------------------------------

    f0, voiced_flag, voiced_probs = librosa.pyin(
        y,
        fmin=F0_MIN,
        fmax=F0_MAX,
        sr=sr,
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

    features["voiced_ratio"] = (
        float(np.mean(voiced_flag))
        if len(voiced_flag) > 0
        else 0.0
    )

    # ----------------------------------------------
    # Validate feature count
    # ----------------------------------------------

    if len(features) != 63:
        raise ValueError(
            f"Expected 63 features, extracted {len(features)}."
        )

    values = np.asarray(list(features.values()), dtype=np.float64)

    if not np.all(np.isfinite(values)):
        raise ValueError("Extracted features contain NaN or infinity.")

    return features


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"Manifest not found: {MANIFEST_PATH}"
        )

    manifest = pd.read_csv(MANIFEST_PATH)

    required_columns = [
        "session",
        "participant_id",
        "split",
        "audio_path",
        "annotation_path"
    ]

    missing_columns = [
        column for column in required_columns
        if column not in manifest.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Manifest is missing columns: {missing_columns}"
        )

    print("=" * 70)
    print("VERBIO AUDIO FEATURE EXTRACTION")
    print("=" * 70)
    print(f"Recordings in manifest: {len(manifest)}")
    print(f"Sample rate: {SAMPLE_RATE}")
    print(f"Expected features per recording: 63")
    print()

    # ----------------------------------------------
    # Resume support
    # ----------------------------------------------

    completed_ids = set()
    results = []

    if OUTPUT_PATH.exists():
        previous = pd.read_csv(OUTPUT_PATH)

        if "recording_id" in previous.columns:
            results = previous.to_dict("records")
            completed_ids = set(
                previous["recording_id"].astype(str)
            )

        print(
            f"Existing completed recordings: {len(completed_ids)}"
        )

    errors = []

    total = len(manifest)
    processed_this_run = 0

    for index, row in manifest.iterrows():

        recording_id = (
            f"{row['session']}_{row['participant_id']}"
        )

        if recording_id in completed_ids:
            continue

        audio_path = Path(row["audio_path"])

        print(
            f"[{index + 1}/{total}] Processing {recording_id}...",
            flush=True
        )

        try:
            if not audio_path.exists():
                raise FileNotFoundError(
                    f"Audio file not found: {audio_path}"
                )

            extracted = extract_features(audio_path)

            # Keep recording metadata and continuous annotation
            # statistics from the manifest.
            record = {
                "recording_id": recording_id,
                "session": row["session"],
                "participant_id": row["participant_id"],
                "split": row["split"],
                "audio_path": row["audio_path"],
                "annotation_path": row["annotation_path"],
                "audio_duration_seconds": row[
                    "audio_duration_seconds"
                ],
                "annotation_rows": row["annotation_rows"],
                "fused_mean": row["fused_mean"],
                "fused_min": row["fused_min"],
                "fused_max": row["fused_max"]
            }

            record.update(extracted)
            results.append(record)
            completed_ids.add(recording_id)

            processed_this_run += 1

        except Exception as error:
            errors.append({
                "recording_id": recording_id,
                "audio_path": str(audio_path),
                "error": str(error),
                "traceback": traceback.format_exc()
            })

            print(
                f"ERROR: {recording_id}: {error}",
                flush=True
            )

        # Save progress periodically.
        if processed_this_run > 0 and (
            processed_this_run % CHECKPOINT_EVERY == 0
        ):
            pd.DataFrame(results).to_csv(
                OUTPUT_PATH,
                index=False,
                encoding="utf-8-sig"
            )

            print(
                f"Checkpoint saved: {len(results)} recordings",
                flush=True
            )

    # ----------------------------------------------
    # Save final results
    # ----------------------------------------------

    if results:
        output_df = pd.DataFrame(results)

        # Keep rows in manifest order.
        output_df = output_df.drop_duplicates(
            subset=["recording_id"],
            keep="last"
        )

        output_df.to_csv(
            OUTPUT_PATH,
            index=False,
            encoding="utf-8-sig"
        )

    if errors:
        pd.DataFrame(errors).to_csv(
            ERRORS_PATH,
            index=False,
            encoding="utf-8-sig"
        )
    elif ERRORS_PATH.exists():
        ERRORS_PATH.unlink()

    # ----------------------------------------------
    # Summary
    # ----------------------------------------------

    print("\n" + "=" * 70)
    print("FEATURE EXTRACTION COMPLETED")
    print("=" * 70)

    print(f"Expected recordings: {total}")
    print(f"Successfully extracted: {len(results)}")
    print(f"Errors in this run: {len(errors)}")

    if results:
        final_df = pd.DataFrame(results)

        print("\nSplit distribution:")
        print(final_df["split"].value_counts())

        feature_columns = [
            column for column in final_df.columns
            if column.startswith((
                "mfcc_",
                "chroma_",
                "zcr_",
                "rms_",
                "spectral_",
                "f0_",
                "voiced_"
            ))
        ]

        print(f"\nNumber of audio features: {len(feature_columns)}")

    print(f"\nFeatures saved to: {OUTPUT_PATH}")

    if errors:
        print(f"Error report saved to: {ERRORS_PATH}")
    else:
        print("No extraction errors.")


if __name__ == "__main__":
    main()
