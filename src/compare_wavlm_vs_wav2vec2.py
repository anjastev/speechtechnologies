import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    f1_score,
    accuracy_score,
)

from experiment_utils import (
    ROOT,
    LABELS,
    make_output_dir,
)


WAVLM_ROOT = (
    ROOT
    / "data"
    / "processed"
    / "COMBINED"
    / "wav2vec2"
    / "embedding_variants"
    / "WavLM_base_plus"
)


def load_wav2vec2():
    X_parts = []
    metadata_parts = []

    datasets = [
        (
            "RAVDESS",
            ROOT / "data" / "processed" / "RAVDESS" / "wav2vec2",
        ),
        (
            "CREMA-D",
            ROOT / "data" / "processed" / "CREMA-D" / "wav2vec2",
        ),
    ]

    for dataset_name, folder in datasets:

        X = np.load(
            folder / "embeddings.npy"
        )

        metadata = pd.read_csv(
            folder / "metadata.csv"
        )

        mask = (
            metadata["emotion"]
            .astype(str)
            .str.lower()
            .isin(LABELS)
        )

        X = X[mask.to_numpy()]

        metadata = metadata.loc[mask].copy()

        metadata["dataset"] = dataset_name

        metadata["actor_id"] = (
            dataset_name
            + "_"
            + metadata["actor_id"].astype(str)
        )

        metadata_parts.append(
            metadata.reset_index(drop=True)
        )

        X_parts.append(X)

    X_combined = np.vstack(
        X_parts
    ).astype(np.float32)

    metadata_combined = pd.concat(
        metadata_parts,
        ignore_index=True,
    )

    return X_combined, metadata_combined


def load_wavlm():
    X_parts = []
    metadata_parts = []

    for dataset_name in [
        "RAVDESS",
        "CREMA-D",
    ]:

        folder = WAVLM_ROOT / dataset_name

        X = np.load(
            folder / "mean_std_1536.npy"
        )

        metadata = pd.read_csv(
            folder / "metadata.csv"
        )

        metadata = metadata.copy()

        metadata["dataset"] = dataset_name

        metadata["actor_id"] = (
            dataset_name
            + "_"
            + metadata["actor_id"].astype(str)
        )

        metadata_parts.append(
            metadata.reset_index(drop=True)
        )

        X_parts.append(X)

    X_combined = np.vstack(
        X_parts
    ).astype(np.float32)

    metadata_combined = pd.concat(
        metadata_parts,
        ignore_index=True,
    )

    return X_combined, metadata_combined


def main():
    print("Вчитување Wav2Vec2...")
    X_wav2vec, meta_wav2vec = load_wav2vec2()

    print("Вчитување WavLM...")
    X_wavlm, meta_wavlm = load_wavlm()

    # Проверка дека embeddings се од истите аудио примероци
    key_columns = [
        "dataset",
        "filename",
        "emotion",
        "actor_id",
    ]

    for column in key_columns:
        meta_wav2vec[column] = (
            meta_wav2vec[column].astype(str)
        )

        meta_wavlm[column] = (
            meta_wavlm[column].astype(str)
        )

    keys_wav2vec = meta_wav2vec[key_columns].reset_index(drop=True)
    keys_wavlm = meta_wavlm[key_columns].reset_index(drop=True)

    if not keys_wav2vec.equals(keys_wavlm):
        raise ValueError(
            "Редоследот или примероците во Wav2Vec2 и WavLM "
            "не се исти. Не може да се направи фер споредба. "
            "Провери ги metadata.csv датотеките."
        )

    y = (
        meta_wav2vec["emotion"]
        .astype(str)
        .str.lower()
        .to_numpy()
    )

    groups = (
        meta_wav2vec["actor_id"]
        .to_numpy()
    )

    embeddings = {
        "Wav2Vec2_mean_std": X_wav2vec,
        "WavLM_mean_std": X_wavlm,
    }

    cv = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    results = []

    for embedding_name, X in embeddings.items():

        print(f"\nТестирање: {embedding_name}")

        fold_f1 = []
        fold_accuracy = []

        for fold, (train_idx, val_idx) in enumerate(
            cv.split(X, y, groups),
            start=1,
        ):

            model = make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    C=1.0,
                    max_iter=3000,
                    class_weight="balanced",
                    random_state=42,
                ),
            )

            model.fit(
                X[train_idx],
                y[train_idx],
            )

            predictions = model.predict(
                X[val_idx]
            )

            score = f1_score(
                y[val_idx],
                predictions,
                average="macro",
                zero_division=0,
            )

            accuracy = accuracy_score(
                y[val_idx],
                predictions,
            )

            fold_f1.append(score)
            fold_accuracy.append(accuracy)

            print(
                f"Fold {fold}: "
                f"Macro F1 = {score:.4f}"
            )

        results.append({
            "embedding_model": embedding_name,
            "macro_f1_mean": np.mean(fold_f1),
            "macro_f1_std": np.std(fold_f1),
            "accuracy_mean": np.mean(fold_accuracy),
        })

    output_dir = make_output_dir(
        "embedding_comparison"
    )

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        output_dir / "wav2vec2_vs_wavlm.csv",
        index=False,
    )

    print("\nКОНЕЧНИ РЕЗУЛТАТИ:")
    print(results_df.to_string(index=False))

    print("\nЗачувано во:")
    print(output_dir)


if __name__ == "__main__":
    main()