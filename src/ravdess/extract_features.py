
import pandas as pd

from tqdm import tqdm

from config import (
    METADATA_PATH,
    FEATURES_PATH,
    PROJECT_ROOT,
    PROCESSED_DIR
)

from feature_utils import extract_features


def main():

    metadata = pd.read_csv(METADATA_PATH)

    rows = []

    for row in tqdm(
        metadata.itertuples(index=False),
        total=len(metadata),
        desc="Extracting features"
    ):

        audio_path = PROJECT_ROOT / row.audio_path

        try:

            features = extract_features(str(audio_path))

            features.update({
                "filename": row.filename,
                "emotion": row.emotion,
                "actor_id": row.actor_id,
                "gender": row.gender,
                "audio_path": row.audio_path
            })

            rows.append(features)

        except Exception as error:

            print(
                f"Error processing {row.filename}: {error}"
            )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(rows)

    df.to_csv(FEATURES_PATH, index=False)

    print("\nFeature extraction completed!")
    print("Processed recordings:", len(df))
    print("Saved to:", FEATURES_PATH)


if __name__ == "__main__":
    main()
