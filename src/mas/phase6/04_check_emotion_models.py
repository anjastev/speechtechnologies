
import json
import joblib

from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]

MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data" / "processed"


def main():

    print("=" * 65)
    print("PHASE 6.4 - EMOTION MODEL INSPECTION")
    print("=" * 65)

    print("\n1. SAVED MODEL FILES")

    model_files = sorted(MODELS_DIR.glob("*.joblib"))

    if not model_files:
        print("No .joblib models found.")

    for path in model_files:

        print(f"\nModel: {path.name}")

        try:
            model = joblib.load(path)

            print(f"Model type: {type(model).__name__}")

            if hasattr(model, "named_steps"):
                print("Pipeline steps:", list(model.named_steps.keys()))

                final_step = list(model.named_steps.values())[-1]

                if hasattr(final_step, "classes_"):
                    print("Classes:", final_step.classes_)

            elif hasattr(model, "classes_"):
                print("Classes:", model.classes_)

            if hasattr(model, "n_features_in_"):
                print("Expected features:", model.n_features_in_)

            if hasattr(model, "feature_names_in_"):
                print("Feature names:")
                print(list(model.feature_names_in_))

        except Exception as error:
            print(f"Could not inspect model: {error}")

    print("\n\n2. JSON METADATA FILES")

    metadata_files = sorted(DATA_DIR.rglob("*.json"))

    if not metadata_files:
        print("No JSON metadata files found.")

    for path in metadata_files:

        print(f"\nMetadata: {path.relative_to(ROOT)}")

        try:
            with open(path, "r", encoding="utf-8") as file:
                data = json.load(file)

            if isinstance(data, dict):

                for key, value in data.items():

                    if isinstance(value, list):
                        print(f"{key}: {len(value)} items")

                        if key in [
                            "feature_columns",
                            "classes",
                            "class_names"
                        ]:
                            print(value)

                    elif isinstance(value, dict):
                        print(f"{key}: dictionary with {len(value)} keys")

                    else:
                        print(f"{key}: {value}")

        except Exception as error:
            print(f"Could not read metadata: {error}")

    print("\n\nInspection completed!")


if __name__ == "__main__":
    main()
