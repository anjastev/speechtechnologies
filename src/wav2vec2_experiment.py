
from pathlib import Path

import joblib
import librosa
import numpy as np
import pandas as pd
import torch

from transformers import AutoFeatureExtractor, AutoModel

from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)


ROOT = Path(__file__).resolve().parents[1]

MODEL_NAME = "facebook/wav2vec2-base"
SAMPLE_RATE = 16000

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("Device:", DEVICE)
print("Loading Wav2Vec2 model...")

extractor = AutoFeatureExtractor.from_pretrained(MODEL_NAME)
wav_model = AutoModel.from_pretrained(MODEL_NAME).to(DEVICE)
wav_model.eval()


DATASETS = {
    "RAVDESS": {
        "folder": "RAVDESS",
        "path_column": "audio_path"
    },
    "CREMA-D": {
        "folder": "CREMA-D",
        "path_column": "file_path"
    }
}


def extract_embedding(audio_path):

    audio, _ = librosa.load(
        audio_path,
        sr=SAMPLE_RATE,
        mono=True
    )

    inputs = extractor(
        audio,
        sampling_rate=SAMPLE_RATE,
        return_tensors="pt",
        padding=True
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.no_grad():
        outputs = wav_model(**inputs)

    hidden = outputs.last_hidden_state.squeeze(0)

    # Mean and standard deviation pooling
    mean_embedding = hidden.mean(dim=0)
    std_embedding = hidden.std(dim=0)

    embedding = torch.cat([
        mean_embedding,
        std_embedding
    ])

    return embedding.cpu().numpy()


def process_dataset(name, settings):

    data_dir = ROOT / "data" / "processed" / settings["folder"]

    metadata_file = data_dir / "common_features.csv"

    df = pd.read_csv(metadata_file)

    path_column = settings["path_column"]

    if path_column not in df.columns:
        raise ValueError(
            f"Missing audio path column: {path_column}"
        )

    output_dir = data_dir / "wav2vec2"
    output_dir.mkdir(exist_ok=True)

    embedding_file = output_dir / "embeddings.npy"
    metadata_output = output_dir / "metadata.csv"

    if embedding_file.exists() and metadata_output.exists():
        print("\nUsing existing embeddings for", name)
        embeddings = np.load(embedding_file)
        metadata = pd.read_csv(metadata_output)
        return embeddings, metadata

    embeddings = []

    for index, row in df.iterrows():

        audio_path = Path(row[path_column])

        if not audio_path.exists():
            raise FileNotFoundError(audio_path)

        print(
            f"{name}: {index + 1}/{len(df)}",
            end="\r"
        )

        embedding = extract_embedding(str(audio_path))
        embeddings.append(embedding)

    embeddings = np.asarray(embeddings)

    metadata = df[[
        "filename",
        "emotion",
        "actor_id"
    ]].copy()

    np.save(embedding_file, embeddings)
    metadata.to_csv(metadata_output, index=False)

    print("\nSaved embeddings:", embeddings.shape)

    return embeddings, metadata


def evaluate_dataset(name, settings):

    X, metadata = process_dataset(name, settings)

    y = metadata["emotion"]
    groups = metadata["actor_id"]

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=42
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups)
    )

    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    models = {
        "SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("model", SVC(
                kernel="rbf",
                C=3,
                gamma="scale",
                class_weight="balanced"
            ))
        ]),
        "Logistic_Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                max_iter=4000,
                class_weight="balanced"
            ))
        ])
    }

    results = []

    output_dir = (
        ROOT / "data" / "processed"
        / settings["folder"] / "wav2vec2"
    )

    for model_name, model in models.items():

        print("\n", name, model_name)

        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)
        macro_f1 = f1_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0
        )

        print("Accuracy:", round(accuracy, 4))
        print("Macro F1:", round(macro_f1, 4))

        print(classification_report(
            y_test,
            predictions,
            zero_division=0
        ))

        joblib.dump(
            model,
            output_dir / f"{model_name}_model.joblib"
        )

        results.append({
            "dataset": name,
            "model": model_name,
            "accuracy": accuracy,
            "macro_f1": macro_f1
        })

    pd.DataFrame(results).to_csv(
        output_dir / "wav2vec2_results.csv",
        index=False
    )

    return results


all_results = []

for name, settings in DATASETS.items():

    all_results.extend(
        evaluate_dataset(name, settings)
    )

final_results = pd.DataFrame(all_results)

final_results.to_csv(
    ROOT / "data" / "processed" / "wav2vec2_comparison.csv",
    index=False
)

print("\nFINAL WAV2VEC2 RESULTS")
print(final_results.to_string(index=False))
