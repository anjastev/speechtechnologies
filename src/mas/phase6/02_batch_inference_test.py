
import json
import joblib
import numpy as np
import pandas as pd
import librosa

from pathlib import Path


# --------------------------------------------------
# PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[3]

MODEL_PATH = ROOT / "models" / "mas_stress_logreg_final.joblib"

METADATA_PATH = (
    ROOT / "data" / "processed" / "MAS"
    / "reports" / "phase5" / "final_model_metadata.json"
)

FEATURES_PATH = (
    ROOT / "data" / "processed" / "MAS"
    / "mas_audio_features.csv"
)

CLIPS_DIR = ROOT / "data" / "raw" / "MAS" / "clips"

OUTPUT_DIR = (
    ROOT / "data" / "processed" / "MAS"
    / "reports" / "phase6"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = OUTPUT_DIR / "batch_inference_results.csv"


# --------------------------------------------------
# AUDIO CONFIGURATION
# --------------------------------------------------

SAMPLE_RATE = 16000
N_MFCC = 13
N_CHROMA = 12
HOP_LENGTH = 256
FRAME_LENGTH = 1024

TEST_SAMPLES = 20


# --------------------------------------------------
# FEATURE EXTRACTION
# --------------------------------------------------

def extract_features(audio_path):

    y, sr = librosa.load(
        audio_path,
        sr=SAMPLE_RATE,
        mono=True
    )

    if len(y) == 0:
        raise ValueError("Empty audio file")

    features = {}

    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=N_MFCC,
        n_fft=FRAME_LENGTH,
        hop_length=HOP_LENGTH
    )

    for i in range(N_MFCC):
        features[f"mfcc_{i+1}_mean"] = float(np.mean(mfcc[i]))
        features[f"mfcc_{i+1}_std"] = float(np.std(mfcc[i]))

    chroma = librosa.feature.chroma_stft(
        y=y,
        sr=sr,
        n_fft=FRAME_LENGTH,
        hop_length=HOP_LENGTH
    )

    for i in range(N_CHROMA):
        features[f"chroma_{i+1}_mean"] = float(np.mean(chroma[i]))
        features[f"chroma_{i+1}_std"] = float(np.std(chroma[i]))

    zcr = librosa.feature.zero_crossing_rate(
        y,
        frame_length=FRAME_LENGTH,
        hop_length=HOP_LENGTH
    )[0]

    features["zcr_mean"] = float(np.mean(zcr))
    features["zcr_std"] = float(np.std(zcr))

    rms = librosa.feature.rms(
        y=y,
        frame_length=FRAME_LENGTH,
        hop_length=HOP_LENGTH
    )[0]

    features["rms_mean"] = float(np.mean(rms))
    features["rms_std"] = float(np.std(rms))

    centroid = librosa.feature.spectral_centroid(
        y=y,
        sr=sr,
        n_fft=FRAME_LENGTH,
        hop_length=HOP_LENGTH
    )[0]

    features["centroid_mean"] = float(np.mean(centroid))
    features["centroid_std"] = float(np.std(centroid))

    bandwidth = librosa.feature.spectral_bandwidth(
        y=y,
        sr=sr,
        n_fft=FRAME_LENGTH,
        hop_length=HOP_LENGTH
    )[0]

    features["bandwidth_mean"] = float(np.mean(bandwidth))
    features["bandwidth_std"] = float(np.std(bandwidth))

    rolloff = librosa.feature.spectral_rolloff(
        y=y,
        sr=sr,
        n_fft=FRAME_LENGTH,
        hop_length=HOP_LENGTH
    )[0]

    features["rolloff_mean"] = float(np.mean(rolloff))
    features["rolloff_std"] = float(np.std(rolloff))

    f0, voiced_flag, voiced_probs = librosa.pyin(
        y,
        fmin=65,
        fmax=400,
        sr=sr,
        frame_length=FRAME_LENGTH,
        hop_length=HOP_LENGTH
    )

    valid_f0 = f0[~np.isnan(f0)]

    if len(valid_f0) > 0:
        features["f0_median"] = float(np.median(valid_f0))
        features["f0_std"] = float(np.std(valid_f0))
    else:
        features["f0_median"] = 0.0
        features["f0_std"] = 0.0

    features["voiced_ratio"] = float(np.mean(voiced_flag))

    return features


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("=" * 65)
    print("PHASE 6.2 - BATCH INFERENCE TEST")
    print("=" * 65)

    # 1. Load model and metadata
    model = joblib.load(MODEL_PATH)

    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    feature_columns = metadata["feature_columns"]

    print("\nModel loaded successfully!")
    print(f"Expected features: {len(feature_columns)}")

    # 2. Load labeled metadata
    df = pd.read_csv(FEATURES_PATH)

    # Use only files available in clips folder
    available_files = {
        path.name for path in CLIPS_DIR.glob("*.wav")
    }

    df = df[df["filename"].isin(available_files)].copy()

    if len(df) < TEST_SAMPLES:
        raise ValueError("Not enough available WAV files.")

    # Deterministic sample of 20 files
    sample = df.sample(
        n=TEST_SAMPLES,
        random_state=42
    ).reset_index(drop=True)

    print(f"\nSelected samples: {len(sample)}")

    # 3. Run inference
    results = []
    failed = []

    for _, row in sample.iterrows():

        filename = row["filename"]
        audio_path = CLIPS_DIR / filename

        try:
            features = extract_features(audio_path)

            if len(features) != len(feature_columns):
                raise ValueError(
                    f"Expected {len(feature_columns)} features, "
                    f"got {len(features)}"
                )

            X = pd.DataFrame(
                [[features[column] for column in feature_columns]],
                columns=feature_columns
            )

            if not np.isfinite(X.to_numpy()).all():
                raise ValueError("Invalid feature values")

            prediction = model.predict(X)[0]
            probabilities = model.predict_proba(X)[0]

            probability_map = dict(
                zip(model.classes_, probabilities)
            )

            confidence = probability_map[prediction] * 100

            actual = row["target"]

            results.append({
                "filename": filename,
                "actual": actual,
                "predicted": prediction,
                "confidence": round(confidence, 2),
                "no_stress_probability": round(
                    probability_map["no_stress"] * 100, 2
                ),
                "stress_probability": round(
                    probability_map["stress"] * 100, 2
                ),
                "correct": actual == prediction
            })

        except Exception as error:
            failed.append({
                "filename": filename,
                "error": str(error)
            })

    # 4. Results table
    results_df = pd.DataFrame(results)

    if results_df.empty:
        raise RuntimeError("No samples were successfully processed.")

    results_df.to_csv(
        OUTPUT_PATH,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n--- INDIVIDUAL PREDICTIONS ---")
    print(
        results_df[
            ["filename", "actual", "predicted", "confidence", "correct"]
        ].to_string(index=False)
    )

    # 5. Summary
    correct_count = int(results_df["correct"].sum())
    total = len(results_df)

    print("\n--- SUMMARY ---")
    print(f"Processed: {total}")
    print(f"Correct: {correct_count}")
    print(f"Incorrect: {total - correct_count}")
    print(f"Accuracy on selected samples: {correct_count / total * 100:.2f}%")

    print("\n--- CLASS DISTRIBUTION ---")
    print("\nActual:")
    print(results_df["actual"].value_counts())

    print("\nPredicted:")
    print(results_df["predicted"].value_counts())

    print("\n--- CONFUSION MATRIX ---")
    print(
        pd.crosstab(
            results_df["actual"],
            results_df["predicted"],
            rownames=["Actual"],
            colnames=["Predicted"],
            dropna=False
        )
    )

    print(f"\nResults saved to: {OUTPUT_PATH}")

    if failed:
        print("\n--- FAILED FILES ---")
        for item in failed:
            print(item)

    print("\nBatch inference completed!")


if __name__ == "__main__":
    main()
