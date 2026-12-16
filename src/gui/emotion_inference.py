
from pathlib import Path

import joblib
import librosa
import numpy as np
import torch

from transformers import AutoFeatureExtractor, AutoModel


ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = ROOT / "models" / "emotion" / "combined_wavlm_mlp.joblib"
METADATA_PATH = ROOT / "models" / "emotion" / "combined_wavlm_mlp_metadata.json"

MODEL_NAME = "microsoft/wavlm-base-plus"
SAMPLE_RATE = 16000

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class EmotionInference:

    def __init__(self):
        self.model = joblib.load(MODEL_PATH)

        import json
        with open(METADATA_PATH, encoding="utf-8") as f:
            metadata = json.load(f)

        self.classes = metadata["classes"]

        self.feature_extractor = AutoFeatureExtractor.from_pretrained(
            MODEL_NAME
        )
        self.wavlm = AutoModel.from_pretrained(
            MODEL_NAME
        ).to(DEVICE)

        self.wavlm.eval()

    def extract_embedding(self, audio_path):
        audio, _ = librosa.load(
            str(audio_path),
            sr=SAMPLE_RATE,
            mono=True
        )

        inputs = self.feature_extractor(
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
            outputs = self.wavlm(**inputs)

        hidden = outputs.last_hidden_state[0]

        mean = hidden.mean(dim=0)
        std = hidden.std(dim=0, correction=0)

        embedding = torch.cat([mean, std])

        return embedding.cpu().numpy().astype(np.float32).reshape(1, -1)

    def predict(self, audio_path):
        embedding = self.extract_embedding(audio_path)

        prediction = int(self.model.predict(embedding)[0])
        probabilities = self.model.predict_proba(embedding)[0]

        emotion = self.classes[prediction]

        scores = {
            label: float(probability)
            for label, probability in zip(
                self.classes,
                probabilities
            )
        }

        return {
            "emotion": emotion,
            "probabilities": scores
        }
