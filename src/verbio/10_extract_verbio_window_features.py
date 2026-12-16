
from pathlib import Path
import numpy as np
import pandas as pd
import librosa
import traceback
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_ROOT = ROOT / "data" / "raw" / "VerBIO"
PROCESSED_ROOT = ROOT / "data" / "processed" / "VerBIO"
REPORT_ROOT = ROOT / "reports" / "verbio"

OUTPUT_FILE = PROCESSED_ROOT / "verbio_window_features_5s.csv"
REPORT_FILE = REPORT_ROOT / "verbio_window_extraction_report.txt"

SAMPLE_RATE = 16000
WINDOW_SIZE = 5
WINDOW_SAMPLES = SAMPLE_RATE * WINDOW_SIZE

N_MFCC = 13
N_CHROMA = 12

N_FFT = 1024
HOP_LENGTH = 256
FRAME_LENGTH = 1024

F0_MIN = 65
F0_MAX = 400

CHECKPOINT_EVERY = 10

# None = process all recordings.
# For a small test, temporarily set to 3.
MAX_RECORDINGS = None


# ============================================================
# FEATURE EXTRACTION
# ============================================================

def extract_features(audio_segment):
    """
    Extracts the same 63 audio features used in the MAS pipeline.
    """

    features = {}

    # MFCC: 13 * mean/std = 26
    mfcc = librosa.feature.mfcc(
        y=audio_segment,
        sr=SAMPLE_RATE,
        n_mfcc=N_MFCC,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH
    )

    for i in range(N_MFCC):
        features[f"mfcc_{i + 1}_mean"] = float(np.mean(mfcc[i]))
        features[f"mfcc_{i + 1}_std"] = float(np.std(mfcc[i]))

    # Chroma: 12 * mean/std = 24
    chroma = librosa.feature.chroma_stft(
        y=audio_segment,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH
    )

    for i in range(N_CHROMA):
        features[f"chroma_{i + 1}_mean"] = float(np.mean(chroma[i]))
        features[f"chroma_{i + 1}_std"] = float(np.std(chroma[i]))

    # Zero Crossing Rate: 2
    zcr = librosa.feature.zero_crossing_rate(
        y=audio_segment,
        frame_length=FRAME_LENGTH,
        hop_length=HOP_LENGTH
    )

    features["zcr_mean"] = float(np.mean(zcr))
    features["zcr_std"] = float(np.std(zcr))

    # RMS: 2
    rms = librosa.feature.rms(
        y=audio_segment,
        frame_length=FRAME_LENGTH,
        hop_length=HOP_LENGTH
    )

    features["rms_mean"] = float(np.mean(rms))
    features["rms_std"] = float(np.std(rms))

    # Spectral Centroid: 2
    centroid = librosa.feature.spectral_centroid(
        y=audio_segment,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH
    )

    features["centroid_mean"] = float(np.mean(centroid))
    features["centroid_std"] = float(np.std(centroid))

    # Spectral Bandwidth: 2
    bandwidth = librosa.feature.spectral_bandwidth(
        y=audio_segment,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH
    )

    features["bandwidth_mean"] = float(np.mean(bandwidth))
    features["bandwidth_std"] = float(np.std(bandwidth))

    # Spectral Rolloff: 2
    rolloff = librosa.feature.spectral_rolloff(
        y=audio_segment,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH
    )

    features["rolloff_mean"] = float(np.mean(rolloff))
    features["rolloff_std"] = float(np.std(rolloff))

    # Fundamental Frequency using pYIN: 3
    f0, voiced_flag, voiced_probs = librosa.pyin(
        audio_segment,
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

    # Clean invalid values, consistent with MAS preprocessing
    for key, value in features.items():
        if not np.isfinite(value):
            features[key] = 0.0

    if len(features) != 63:
        raise ValueError(
            f"Expected 63 features, extracted {len(features)}"
        )

    return features


# ============================================================
# DATASET HELPERS
# ============================================================

def load_participant_splits():
    train_file = DATA_ROOT / "train_pid_annotation.csv"
    test_file = DATA_ROOT / "test_pid_annotation.csv"

    if not train_file.exists() or not test_file.exists():
        raise FileNotFoundError(
            "Participant split CSV files were not found."
        )

    train_df = pd.read_csv(train_file)
    test_df = pd.read_csv(test_file)

    train_ids = set(
        train_df.iloc[:, 0].dropna().astype(str).str.strip()
    )

    test_ids = set(
        test_df.iloc[:, 0].dropna().astype(str).str.strip()
    )

    overlap = train_ids.intersection(test_ids)

    if overlap:
        raise ValueError(
            f"Participant overlap between train and test: {overlap}"
        )

    return train_ids, test_ids


def find_audio_file(session, participant):
    audio_dir = DATA_ROOT / session / "Audio"

    filename = f"{session}_{participant}_AUDIO_PPT.wav"
    audio_path = audio_dir / filename

    return audio_path if audio_path.exists() else None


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
        subset=["session", "participant", "window_index"],
        keep="last"
    )

    combined.to_csv(OUTPUT_FILE, index=False)


# ============================================================
# MAIN
# ============================================================

def main():
    PROCESSED_ROOT.mkdir(parents=True, exist_ok=True)
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)

    train_ids, test_ids = load_participant_splits()

    annotation_files = sorted(
        DATA_ROOT.glob("*/Annotation/*_annotation.csv")
    )

    # Keep only annotations with a matching audio file
    recordings = []

    for annotation_path in annotation_files:
        filename = annotation_path.name
        session = annotation_path.parent.parent.name

        prefix = f"{session}_"
        suffix = "_annotation.csv"

        if not filename.startswith(prefix):
            continue

        participant = filename[len(prefix):-len(suffix)]

        audio_path = find_audio_file(session, participant)

        if audio_path is None:
            continue

        if participant in train_ids:
            split = "train"
        elif participant in test_ids:
            split = "test"
        else:
            print(
                f"[SKIP] Participant not found in official split: "
                f"{participant}"
            )
            continue

        recordings.append({
            "session": session,
            "participant": participant,
            "split": split,
            "annotation_path": annotation_path,
            "audio_path": audio_path
        })

    if MAX_RECORDINGS is not None:
        recordings = recordings[:MAX_RECORDINGS]

    print("=" * 65)
    print("VERBIO 5-SECOND WINDOW FEATURE EXTRACTION")
    print("=" * 65)
    print(f"Matched recordings: {len(recordings)}")
    print(f"Train participants: {len(train_ids)}")
    print(f"Test participants: {len(test_ids)}")
    print(f"Window size: {WINDOW_SIZE} seconds")
    print(f"Expected audio features: 63")
    print(f"Output: {OUTPUT_FILE}")
    print("=" * 65)

    # Resume support
    completed_keys = set()

    if OUTPUT_FILE.exists():
        existing = pd.read_csv(OUTPUT_FILE)

        required_key_columns = {
            "session", "participant", "window_index"
        }

        if required_key_columns.issubset(existing.columns):
            for _, row in existing.iterrows():
                completed_keys.add((
                    str(row["session"]),
                    str(row["participant"]),
                    int(row["window_index"])
                ))

            print(
                f"Existing windows found for resume: "
                f"{len(completed_keys)}"
            )
        else:
            raise ValueError(
                "Existing output file has an unexpected structure. "
                "Rename or remove it before starting."
            )

    new_rows = []
    report_lines = []

    total_windows = 0
    skipped_windows = 0
    failed_recordings = 0
    processed_recordings = 0

    for recording_index, recording in enumerate(recordings, start=1):
        session = recording["session"]
        participant = recording["participant"]
        split = recording["split"]

        annotation_path = recording["annotation_path"]
        audio_path = recording["audio_path"]

        print(
            f"\n[{recording_index}/{len(recordings)}] "
            f"{session} | {participant} | {split}"
        )

        try:
            annotation_df = pd.read_csv(annotation_path)

            required_columns = {"Time (s)", "Fused"}

            if not required_columns.issubset(annotation_df.columns):
                raise ValueError(
                    f"Missing annotation columns: {required_columns}"
                )

            annotation_df = annotation_df[
                ["Time (s)", "Fused"]
            ].copy()

            annotation_df["Time (s)"] = pd.to_numeric(
                annotation_df["Time (s)"],
                errors="coerce"
            )

            annotation_df["Fused"] = pd.to_numeric(
                annotation_df["Fused"],
                errors="coerce"
            )

            annotation_df = annotation_df.dropna()

            annotation_df = annotation_df.sort_values(
                "Time (s)"
            )

            if annotation_df["Time (s)"].duplicated().any():
                raise ValueError(
                    "Duplicate annotation timestamps found."
                )

            # Load full recording once; crop windows using sample indices.
            audio, sr = librosa.load(
                audio_path,
                sr=SAMPLE_RATE,
                mono=True
            )

            if sr != SAMPLE_RATE:
                raise ValueError(
                    f"Unexpected sample rate: {sr}"
                )

            if len(audio) < WINDOW_SAMPLES:
                print("[SKIP] Recording shorter than 5 seconds.")
                continue

            recording_duration = len(audio) / SAMPLE_RATE

            # Map annotation timestamps to one-second intervals:
            # timestamp t is treated as the label for [t, t+1).
            annotation_times = annotation_df["Time (s)"].to_numpy()
            annotation_values = annotation_df["Fused"].to_numpy()

            recording_windows = 0

            max_full_windows = len(audio) // WINDOW_SAMPLES

            for window_index in range(max_full_windows):
                start_sec = window_index * WINDOW_SIZE
                end_sec = start_sec + WINDOW_SIZE

                key = (
                    session,
                    participant,
                    window_index
                )

                if key in completed_keys:
                    continue

                expected_times = np.arange(
                    start_sec,
                    end_sec,
                    dtype=float
                )

                # Require one annotation point for each second.
                mask = (
                    (annotation_times >= start_sec - 0.01) &
                    (annotation_times < end_sec - 0.01)
                )

                window_times = annotation_times[mask]
                window_labels = annotation_values[mask]

                if len(window_times) != WINDOW_SIZE:
                    skipped_windows += 1
                    continue

                if not np.allclose(
                    window_times,
                    expected_times,
                    atol=0.01
                ):
                    skipped_windows += 1
                    continue

                if not np.all(np.isfinite(window_labels)):
                    skipped_windows += 1
                    continue

                start_sample = start_sec * SAMPLE_RATE
                end_sample = end_sec * SAMPLE_RATE

                audio_segment = audio[start_sample:end_sample]

                # Do not pad incomplete audio windows.
                if len(audio_segment) != WINDOW_SAMPLES:
                    skipped_windows += 1
                    continue

                features = extract_features(audio_segment)

                row = {
                    "session": session,
                    "participant": participant,
                    "split": split,
                    "window_index": window_index,
                    "start_sec": start_sec,
                    "end_sec": end_sec,
                    "window_size": WINDOW_SIZE,
                    "annotation_file": annotation_path.name,
                    "audio_file": audio_path.name,
                    "fused_mean": float(np.mean(window_labels)),
                    "fused_min": float(np.min(window_labels)),
                    "fused_max": float(np.max(window_labels)),
                    "fused_std": float(np.std(window_labels))
                }

                row.update(features)

                new_rows.append(row)
                completed_keys.add(key)

                recording_windows += 1
                total_windows += 1

                if len(new_rows) >= CHECKPOINT_EVERY:
                    save_checkpoint(new_rows)
                    new_rows.clear()

            processed_recordings += 1

            print(
                f"  Extracted windows: {recording_windows} | "
                f"Audio duration: {recording_duration:.2f}s"
            )

            report_lines.append(
                f"{session},{participant},{split},"
                f"{recording_duration:.3f},{recording_windows}"
            )

        except Exception as error:
            failed_recordings += 1

            print(f"[ERROR] {session} {participant}: {error}")

            report_lines.append(
                f"ERROR,{session},{participant},{str(error)}"
            )

            traceback.print_exc()

    # Save remaining rows
    save_checkpoint(new_rows)

    # Final output validation
    if OUTPUT_FILE.exists():
        final_df = pd.read_csv(OUTPUT_FILE)

        feature_columns = [
            column for column in final_df.columns
            if column.startswith((
                "mfcc_", "chroma_"
            ))
        ]

        other_feature_columns = [
            "zcr_mean", "zcr_std",
            "rms_mean", "rms_std",
            "centroid_mean", "centroid_std",
            "bandwidth_mean", "bandwidth_std",
            "rolloff_mean", "rolloff_std",
            "f0_median", "f0_std",
            "voiced_ratio"
        ]

        feature_count = (
            len(feature_columns) +
            len([
                col for col in other_feature_columns
                if col in final_df.columns
            ])
        )

        final_df = final_df.replace(
            [np.inf, -np.inf],
            np.nan
        )

        numeric_columns = final_df.select_dtypes(
            include=[np.number]
        ).columns

        final_df[numeric_columns] = final_df[
            numeric_columns
        ].fillna(0)

        final_df.to_csv(OUTPUT_FILE, index=False)

        print("\n" + "=" * 65)
        print("EXTRACTION COMPLETED")
        print("=" * 65)
        print(f"Total rows in output: {len(final_df)}")
        print(f"Audio feature columns: {feature_count}")
        print(
            f"Train windows: "
            f"{(final_df['split'] == 'train').sum()}"
        )
        print(
            f"Test windows: "
            f"{(final_df['split'] == 'test').sum()}"
        )
        print(
            f"Unique participants: "
            f"{final_df['participant'].nunique()}"
        )
        print(f"Skipped windows this run: {skipped_windows}")
        print(f"Failed recordings: {failed_recordings}")
        print(f"Output: {OUTPUT_FILE}")

        if feature_count != 63:
            print(
                "[WARNING] Expected 63 audio features, "
                f"found {feature_count}."
            )

        if final_df["participant"].nunique() != (
            len(train_ids) + len(test_ids)
        ):
            print(
                "[INFO] Not every official participant necessarily "
                "has a matched recording with complete windows."
            )

    with open(REPORT_FILE, "w", encoding="utf-8") as file:
        file.write("VerBIO 5-second window feature extraction\n")
        file.write("=" * 55 + "\n")
        file.write(f"Window size: {WINDOW_SIZE} seconds\n")
        file.write(f"Sample rate: {SAMPLE_RATE}\n")
        file.write(f"Expected features: 63\n")
        file.write(f"Processed recordings: {processed_recordings}\n")
        file.write(f"Failed recordings: {failed_recordings}\n")
        file.write(f"Skipped windows: {skipped_windows}\n")
        file.write("\nRecording details:\n")
        file.write("\n".join(report_lines))

    print(f"\nReport saved to: {REPORT_FILE}")


if __name__ == "__main__":
    main()
