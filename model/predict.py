"""
model/predict.py

Loads the exported model artifacts and exposes a single inference(data)
function, as required by the project's Streamlit application structure
(Section 2.2 of the project guide).
"""

import os

import joblib
import numpy as np

from model.preprocess import clean_text

# Resolve artifact paths relative to this file, so the app works regardless
# of the working directory it's launched from.
_BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_ARTIFACTS_DIR = os.path.join(_BASE_DIR, "model_artifacts")

_MODEL_PATH = os.path.join(_ARTIFACTS_DIR, "news_classifier.pkl")
_VECTORIZER_PATH = os.path.join(_ARTIFACTS_DIR, "tfidf_vectorizer.pkl")
_LABEL_ENCODER_PATH = os.path.join(_ARTIFACTS_DIR, "label_encoder.pkl")


def _load_artifacts():
    """Load model, vectorizer, and label encoder once at import time."""
    missing = [
        p for p in [_MODEL_PATH, _VECTORIZER_PATH, _LABEL_ENCODER_PATH]
        if not os.path.exists(p)
    ]
    if missing:
        raise FileNotFoundError(
            "Missing model artifact(s): "
            + ", ".join(missing)
            + ". Run the training notebook's export cell first, or place the "
              ".pkl files inside the 'model_artifacts/' folder."
        )

    model = joblib.load(_MODEL_PATH)
    vectorizer = joblib.load(_VECTORIZER_PATH)
    label_encoder = joblib.load(_LABEL_ENCODER_PATH)
    return model, vectorizer, label_encoder


_MODEL, _VECTORIZER, _LABEL_ENCODER = _load_artifacts()


def inference(data: str) -> dict:
    """
    Run end-to-end inference on a single piece of raw text.

    Args:
        data: Raw article text (or headline / pasted content) as a string.

    Returns:
        A dictionary with:
            - "category": predicted category label (str)
            - "confidence": probability of the predicted class (float, 0-1)
            - "all_probabilities": dict mapping every category -> probability
    """
    if not data or not isinstance(data, str) or not data.strip():
        raise ValueError("Input text is empty. Please provide article text.")

    cleaned = clean_text(data)

    if not cleaned.strip():
        raise ValueError(
            "After cleaning, no usable text remained. "
            "Please provide a longer or more descriptive article."
        )

    vectorized = _VECTORIZER.transform([cleaned])

    probabilities = _MODEL.predict_proba(vectorized)[0]
    predicted_idx = int(np.argmax(probabilities))
    predicted_label = _LABEL_ENCODER.inverse_transform([predicted_idx])[0]

    all_probs = {
        category: float(prob)
        for category, prob in zip(_LABEL_ENCODER.classes_, probabilities)
    }

    return {
        "category": predicted_label,
        "confidence": float(probabilities[predicted_idx]),
        "all_probabilities": dict(
            sorted(all_probs.items(), key=lambda kv: kv[1], reverse=True)
        ),
    }
