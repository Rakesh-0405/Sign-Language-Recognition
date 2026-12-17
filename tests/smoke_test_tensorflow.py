"""
END-TO-END SMOKE TEST (needs TensorFlow). Run it on your PC after installing the
requirements to confirm that training, evaluation, saving, loading and prediction
all work on your machine:

    python tests/smoke_test_tensorflow.py

It creates a throw-away dataset of 3 simple shapes (circle / square / triangle) in a
temporary folder, trains for a few epochs, evaluates, reloads the model and predicts.
It does NOT touch your real data/ or models/ folders. The shapes are NOT sign-language
hands - this only checks that the software pipeline runs.
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import config                                   # noqa: E402  (sets TF log level first)
from synthetic import shape_image               # noqa: E402
from train_model import run_training            # noqa: E402
from utils.predictor import SignPredictor       # noqa: E402
from utils.preprocessing import imwrite_unicode, preprocess_roi   # noqa: E402

SHAPES = {"A": "circle", "B": "square", "C": "triangle"}


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for split, n in (("train", 40), ("test", 12)):
            for label, kind in SHAPES.items():
                for i in range(n):
                    seed = i + (1000 if split == "test" else 0)
                    img = preprocess_roi(shape_image(kind, seed=seed, hand_dark=bool(i % 2)))
                    imwrite_unicode(tmp / split / label / f"{label}_{i + 1:05d}.png", img)

        result = run_training(
            train_dir=tmp / "train", test_dir=tmp / "test",
            model_path=tmp / "m" / "model.keras", labels_path=tmp / "m" / "labels.json",
            output_dir=tmp / "out", epochs=4, batch_size=16, augment=True)

        predictor = SignPredictor(model_path=tmp / "m" / "model.keras",
                                  labels_path=tmp / "m" / "labels.json")
        pred = predictor.predict_roi(shape_image("square", seed=5))
        print("\nPrediction on a new synthetic square:", pred.label, f"{pred.confidence:.2f}")

        for name in ("classification_report.txt", "confusion_matrix.png", "training_curves.png"):
            assert (tmp / "out" / name).exists(), f"missing output file {name}"
        assert result["test_metrics"] is not None
        print("\nSMOKE TEST PASSED - TensorFlow, training, evaluation and prediction all run.")


if __name__ == "__main__":
    main()
