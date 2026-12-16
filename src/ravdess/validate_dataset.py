
import pandas as pd
import soundfile as sf

from config import (
    METADATA_PATH,
    PROJECT_ROOT,
    EMOTIONS
)


EXPECTED_FILES = 1440


def main():

    if not METADATA_PATH.exists():
        raise FileNotFoundError("Run build_metadata.py first.")

    df = pd.read_csv(METADATA_PATH)

    print("RAVDESS DATASET VALIDATION")
    print("--------------------------")

    print("Total files:", len(df))
    print("Unique actors:", df["actor_id"].nunique())
    print("Unique emotions:", df["emotion"].nunique())

    if len(df) == EXPECTED_FILES:
        print("File count: OK")
    else:
        print("WARNING: Expected", EXPECTED_FILES, "files")

    expected = set(EMOTIONS.values())
    actual = set(df["emotion"])

    print("Missing emotions:", expected - actual)

    missing = []
    unreadable = []
    sample_rates = {}

    for relative_path in df["audio_path"]:

        path = PROJECT_ROOT / relative_path

        if not path.exists():
            missing.append(str(path))
            continue

        try:
            info = sf.info(str(path))

            sample_rates[info.samplerate] = (
                sample_rates.get(info.samplerate, 0) + 1
            )

        except Exception as error:
            unreadable.append((str(path), str(error)))

    print("Missing files:", len(missing))
    print("Unreadable files:", len(unreadable))
    print("Sample rates:", sample_rates)

    print("\nFiles per actor:")
    print(df.groupby("actor_id").size())

    if missing:
        print("\nFirst missing files:", missing[:5])

    if unreadable:
        print("\nFirst unreadable files:", unreadable[:5])


if __name__ == "__main__":
    main()
