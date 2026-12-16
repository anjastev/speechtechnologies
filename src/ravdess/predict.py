
import argparse
import joblib
import pandas as pd

from config import MODEL_PATH
from feature_utils import extract_features


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "audio",
        help="Path to audio WAV file"
    )

    args = parser.parse_args()

    bundle = joblib.load(MODEL_PATH)

    features = extract_features(args.audio)

    X = pd.DataFrame([features])

    X = X.reindex(
        columns=bundle["feature_columns"],
        fill_value=0
    )

    model = bundle["model"]

    prediction = model.predict(X)[0]

    print("\nPredicted emotion:", prediction)

    probabilities = model.predict_proba(X)[0]

    classes = model.named_steps["classifier"].classes_

    ranking = sorted(
        zip(classes, probabilities),
        key=lambda item: item[1],
        reverse=True
    )

    print("\nClass probabilities:")

    for label, probability in ranking:

        print(f"{label:12s}: {probability:.3f}")


if __name__ == "__main__":
    main()
