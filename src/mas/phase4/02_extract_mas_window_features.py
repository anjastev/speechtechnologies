
from pathlib import Path
import numpy as np
import pandas as pd
import librosa
import warnings
import traceback

warnings.filterwarnings("ignore", category=UserWarning)

# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[3]

AUDIO_DIR = ROOT / "data" / "raw" / "MAS" / "clips"
METADATA_FILE = (
    ROOT / "data" / "processed" / "MAS" / "mas_audio_metadata.csv"
)

OUTPUT_DIR = ROOT / "data" / "processed" / "MAS"
REPORT_DIR = ROOT / "reports" / "mas"

OUTPUT_FILE = OUTPUT_DIR / "mas_window_features_5s.csv"
REPORT_FILE = REPORT_DIR / "mas_window_extraction_report.txt"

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

# None = all recordings.
# For a small test, temporarily set to 3.
MAX_RECORDINGS = None


# ============================================================
# FEATURE EXTRACTION
# Same configuration as MAS and VerBIO
# ============================================================

def extract_features(audio_segment):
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

    # Clean invalid values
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
        subset=["filename", "window_index"],
        keep="last"
    )

    combined.to_csv(OUTPUT_FILE, index=False)


# ============================================================
# MAIN
# ============================================================

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    if not METADATA_FILE.exists():
        raise FileNotFoundError(
            f"MAS metadata file not found: {METADATA_FILE}"
        )

    if not AUDIO_DIR.exists():
        raise FileNotFoundError(
            f"MAS audio directory not found: {AUDIO_DIR}"
        )

    metadata = pd.read_csv(METADATA_FILE)

    required_columns = {"filename", "source_video", "target"}

    if not required_columns.issubset(metadata.columns):
        raise ValueError(
            f"Metadata must contain: {required_columns}. "
            f"Found: {list(metadata.columns)}"
        )

    metadata = metadata.dropna(
        subset=["filename", "target"]
    ).copy()

    metadata["filename"] = metadata["filename"].astype(str)
    metadata["target"] = metadata["target"].astype(str).str.strip()

    invalid_labels = set(metadata["target"]) - {
        "stress", "no_stress"
    }

    if invalid_labels:
        raise ValueError(
            f"Unexpected MAS labels found: {invalid_labels}"
        )

    if metadata["filename"].duplicated().any():
        duplicates = metadata[
            metadata["filename"].duplicated(keep=False)
        ]

        raise ValueError(
            "Duplicate filenames found in metadata:\n"
            f"{duplicates[['filename', 'target']]}"
        )

    recordings = []

    for _, row in metadata.iterrows():
        filename = row["filename"]
        audio_filename = Path(filename).stem + ".wav"
        audio_path = AUDIO_DIR / audio_filename

        if not audio_path.exists():
            print(f"[MISSING AUDIO] {audio_filename}")
            continue

        recordings.append({
            "filename": filename,
            "audio_filename": audio_filename,
            "audio_path": audio_path,
            "source_video": row["source_video"],
            "target": row["target"]
        })

    if MAX_RECORDINGS is not None:
        recordings = recordings[:MAX_RECORDINGS]

    print("=" * 65)
    print("MAS 5-SECOND WINDOW FEATURE EXTRACTION")
    print("=" * 65)
    print(f"Metadata rows: {len(metadata)}")
    print(f"Matched recordings: {len(recordings)}")
    print(f"Window size: {WINDOW_SIZE} seconds")
    print("Expected audio features: 63")
    print(f"Output: {OUTPUT_FILE}")
    print("=" * 65)

    # Resume support
    completed_keys = set()

    if OUTPUT_FILE.exists():
        existing = pd.read_csv(OUTPUT_FILE)

        required_key_columns = {
            "filename", "window_index"
        }

        if not required_key_columns.issubset(existing.columns):
            raise ValueError(
                "Existing output file has an unexpected structure. "
                "Rename it before starting."
            )

        for _, row in existing.iterrows():
            completed_keys.add((
                str(row["filename"]),
                int(row["window_index"])
            ))

        print(
            f"Existing windows found for resume: "
            f"{len(completed_keys)}"
        )

    new_rows = []
    report_lines = []

    total_new_windows = 0
    skipped_short_recordings = 0
    failed_recordings = 0
    missing_audio_count = len(metadata) - len(recordings)

    for recording_index, recording in enumerate(
        recordings, start=1
    ):
        filename = recording["filename"]
        audio_filename = recording["audio_filename"]
        audio_path = recording["audio_path"]
        target = recording["target"]
        source_video = recording["source_video"]

        print(
            f"\n[{recording_index}/{len(recordings)}] "
            f"{audio_filename} | label={target}"
        )

        try:
            # Load full recording once
            audio, sr = librosa.load(
                audio_path,
                sr=SAMPLE_RATE,
                mono=True
            )

            if sr != SAMPLE_RATE:
                raise ValueError(
                    f"Unexpected sample rate: {sr}"
                )

            duration = len(audio) / SAMPLE_RATE

            # Only complete non-overlapping 5-second windows
            number_of_windows = len(audio) // WINDOW_SAMPLES

            if number_of_windows == 0:
                skipped_short_recordings += 1
                print(
                    f"  [SKIP] Recording shorter than "
                    f"{WINDOW_SIZE} seconds: {duration:.2f}s"
                )
                continue

            recording_new_windows = 0

            for window_index in range(number_of_windows):
                key = (filename, window_index)

                if key in completed_keys:
                    continue

                start_sec = window_index * WINDOW_SIZE
                end_sec = start_sec + WINDOW_SIZE

                start_sample = start_sec * SAMPLE_RATE
                end_sample = end_sec * SAMPLE_RATE

                audio_segment = audio[
                    start_sample:end_sample
                ]

                # Do not pad incomplete windows
                if len(audio_segment) != WINDOW_SAMPLES:
                    continue

                features = extract_features(audio_segment)

                row = {
                    "filename": filename,
                    "audio_filename": audio_filename,
                    "source_video": source_video,
                    "target": target,
                    "window_index": window_index,
                    "start_sec": start_sec,
                    "end_sec": end_sec,
                    "window_size": WINDOW_SIZE,
                    "recording_duration": duration
                }

                row.update(features)

                new_rows.append(row)
                completed_keys.add(key)

                recording_new_windows += 1
                total_new_windows += 1

                if len(new_rows) >= CHECKPOINT_EVERY:
                    save_checkpoint(new_rows)
                    new_rows.clear()

            print(
                f"  Duration: {duration:.2f}s | "
                f"Windows extracted: {recording_new_windows} | "
                f"Total windows: {total_new_windows}"
            )

            report_lines.append(
                f"{filename},{target},{duration:.3f},"
                f"{number_of_windows},{recording_new_windows}"
            )

        except Exception as error:
            failed_recordings += 1

            print(f"[ERROR] {audio_filename}: {error}")
            traceback.print_exc()

            report_lines.append(
                f"ERROR,{filename},{str(error)}"
            )

    # Save remaining rows
    save_checkpoint(new_rows)

    # Final validation
    if OUTPUT_FILE.exists():
        final_df = pd.read_csv(OUTPUT_FILE)

        feature_columns = [
            col for col in final_df.columns
            if col.startswith(("mfcc_", "chroma_"))
        ]

        other_features = [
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
            sum(col in final_df.columns for col in other_features)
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
        print("MAS EXTRACTION COMPLETED")
        print("=" * 65)
        print(f"Total rows in output: {len(final_df)}")
        print(f"Audio feature columns: {feature_count}")
        print(
            f"Unique recordings: "
            f"{final_df['filename'].nunique()}"
        )
        print(
            f"Stress windows: "
            f"{(final_df['target'] == 'stress').sum()}"
        )
        print(
            f"No-stress windows: "
            f"{(final_df['target'] == 'no_stress').sum()}"
        )
        print(
            f"Short recordings skipped: "
            f"{skipped_short_recordings}"
        )
        print(f"Missing audio files: {missing_audio_count}")
        print(f"Failed recordings: {failed_recordings}")
        print(f"Output: {OUTPUT_FILE}")

        if feature_count != 63:
            print(
                "[WARNING] Expected 63 features, "
                f"found {feature_count}"
            )

    with open(REPORT_FILE, "w", encoding="utf-8") as file:
        file.write("MAS 5-second window feature extraction\n")
        file.write("=" * 55 + "\n")
        file.write(f"Window size: {WINDOW_SIZE} seconds\n")
        file.write(f"Sample rate: {SAMPLE_RATE}\n")
        file.write("Expected features: 63\n")
        file.write(f"Processed recordings: {len(recordings)}\n")
        file.write(f"Missing audio files: {missing_audio_count}\n")
        file.write(f"Short recordings skipped: {skipped_short_recordings}\n")
        file.write(f"Failed recordings: {failed_recordings}\n")
        file.write(f"New windows this run: {total_new_windows}\n")
        file.write("\nRecording details:\n")
        file.write("\n".join(report_lines))

    print(f"\nReport saved to: {REPORT_FILE}")


if __name__ == "__main__":
    main()
