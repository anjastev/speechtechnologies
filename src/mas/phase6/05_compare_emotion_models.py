
from pathlib import Path
import joblib

ROOT = Path(__file__).resolve().parents[3]

RAVDESS_PATH = (
    ROOT / "data" / "processed" / "RAVDESS"
    / "ravdess_emotion_model.joblib"
)

CREMAD_PATH = (
    ROOT / "data" / "processed" / "CREMA-D"
    / "cremad_emotion_model.joblib"
)

models = {
    "RAVDESS": joblib.load(RAVDESS_PATH),
    "CREMA-D": joblib.load(CREMAD_PATH)
}

for name, bundle in models.items():
    print(f"\n{name}")
    print("-" * 40)

    if isinstance(bundle, dict):
        model = bundle["model"]
        print("Feature count:", len(bundle["feature_columns"]))
        print("Saved labels:", bundle["labels"])
    else:
        model = bundle
        print("Feature count:", model.n_features_in_)

    print("Classes:", model.classes_)
    print("Pipeline:", model.named_steps.keys())

    final_step = list(model.named_steps.values())[-1]
    print("Probability support:", final_step.probability
          if hasattr(final_step, "probability") else "N/A")
