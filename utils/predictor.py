"""
Sign classification ("Classification -> Output class" in the report's flow chart)
and smoothing of the live predictions.
"""
import json
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import config
from utils.preprocessing import (is_binary_image, prepare_binary, preprocess_roi,
                                 center_square_crop, to_model_input)


class ModelNotFoundError(Exception):
    """Raised when no trained model exists yet."""


@dataclass
class Prediction:
    label: str
    confidence: float
    probabilities: np.ndarray
    labels: list
    processed: np.ndarray          # the binary image that was given to the CNN

    def top_k(self, k=3):
        order = np.argsort(self.probabilities)[::-1][:k]
        return [(self.labels[i], float(self.probabilities[i])) for i in order]


class SignPredictor:
    """Loads the trained CNN and predicts the sign in an image."""

    def __init__(self, model=None, labels=None, model_path=None, labels_path=None):
        if model is None:
            model_path = Path(model_path or config.MODEL_PATH)
            labels_path = Path(labels_path or config.LABELS_PATH)
            if not model_path.exists() or not labels_path.exists():
                raise ModelNotFoundError(
                    "No trained model found. Train one first with:  python train_model.py")
            import tensorflow as tf
            model = tf.keras.models.load_model(str(model_path), compile=False)
            labels = json.loads(labels_path.read_text(encoding="utf-8"))
        if labels is None:
            raise ValueError("labels must be given together with a model.")
        self.model = model
        self.labels = list(labels)

        output_shape = getattr(model, "output_shape", None)
        if output_shape and output_shape[-1] != len(self.labels):
            raise ValueError(
                f"The model has {output_shape[-1]} outputs but labels.json lists "
                f"{len(self.labels)} classes. Re-run python train_model.py.")

    # -- core ---------------------------------------------------------------
    def predict_binary(self, binary):
        """Predict from an already preprocessed binary image."""
        batch = to_model_input(binary)
        probabilities = np.asarray(self.model(batch, training=False))[0]
        index = int(np.argmax(probabilities))
        return Prediction(label=self.labels[index], confidence=float(probabilities[index]),
                          probabilities=probabilities, labels=self.labels, processed=binary)

    def predict_roi(self, roi_bgr):
        """Predict from a colour region of interest (webcam / video frame)."""
        return self.predict_binary(preprocess_roi(roi_bgr))

    def predict_image(self, image_bgr):
        """Predict from an uploaded picture (colour photo or an already-binary image)."""
        if is_binary_image(image_bgr):
            return self.predict_binary(prepare_binary(image_bgr))
        return self.predict_roi(center_square_crop(image_bgr))


class PredictionSmoother:
    """Majority vote over the last few frames so the output does not flicker."""

    def __init__(self, window=None, threshold=None):
        self.window = window or config.SMOOTHING_WINDOW
        self.threshold = config.CONFIDENCE_THRESHOLD if threshold is None else threshold
        self._history = deque(maxlen=self.window)

    def reset(self):
        self._history.clear()

    def update(self, label, confidence):
        """Add one frame result. Returns (stable_label or None, mean_confidence).

        None means 'uncertain' (low confidence or no clear majority).
        """
        self._history.append((label if confidence >= self.threshold else None, confidence))
        votes = Counter(lbl for lbl, _ in self._history)
        winner, count = votes.most_common(1)[0]
        if winner is None or count < (len(self._history) // 2 + 1):
            return None, confidence
        confidences = [c for lbl, c in self._history if lbl == winner]
        return winner, float(np.mean(confidences))
