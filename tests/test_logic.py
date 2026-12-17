"""Tests for dataset helpers, dataset preparation, evaluation maths and the predictor
(with a stub model, so TensorFlow is not needed)."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import config
import prepare_dataset
from synthetic import shape_image
from utils import dataset, evaluation
from utils.predictor import PredictionSmoother, SignPredictor
from utils.preprocessing import imwrite_unicode, preprocess_roi


class StubModel:
    """Pretends to be a Keras model: always says class 1 with 90% probability."""
    output_shape = (None, 3)

    def __call__(self, batch, training=False):
        assert batch.shape[1:] == (config.IMAGE_SIZE, config.IMAGE_SIZE, 1)
        return np.array([[0.05, 0.90, 0.05]], dtype=np.float32)


class DatasetTests(unittest.TestCase):
    def make_split(self, root, counts):
        for label, n in counts.items():
            for i in range(n):
                imwrite_unicode(Path(root) / label / f"{label}_{i + 1:05d}.png",
                                preprocess_roi(shape_image("circle", seed=i)))

    def test_counting_and_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.make_split(tmp, {"C": 2, "A": 3, "B": 1})
            (Path(tmp) / "EMPTY").mkdir()
            self.assertEqual(list(dataset.count_images_per_class(tmp).items()),
                             [("A", 3), ("B", 1), ("C", 2)])

    def test_next_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.make_split(tmp, {"A": 3})
            self.assertEqual(dataset.next_image_index(Path(tmp) / "A", "A"), 4)
            self.assertEqual(dataset.next_image_index(Path(tmp) / "Z", "Z"), 1)

    def test_validation_messages(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(dataset.DatasetError):
                dataset.validate_train_dir(tmp)                       # empty
            self.make_split(tmp, {"A": 30})
            with self.assertRaises(dataset.DatasetError):
                dataset.validate_train_dir(tmp)                       # one class only
            self.make_split(tmp, {"B": 5})
            with self.assertRaises(dataset.DatasetError):
                dataset.validate_train_dir(tmp)                       # B too small
            self.make_split(tmp, {"B": 30})
            counts = dataset.validate_train_dir(tmp, min_images=20)
            self.assertEqual(counts, {"A": 30, "B": 30})

    def test_test_dir_must_match_classes(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.make_split(tmp, {"A": 2})
            with self.assertRaises(dataset.DatasetError):
                dataset.validate_test_dir(tmp, ["A", "B"])
            self.assertEqual(dataset.validate_test_dir(tmp, ["A"]), {"A": 2})

    def test_prepare_dataset_splits_and_converts(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, train, test = Path(tmp) / "src", Path(tmp) / "train", Path(tmp) / "test"
            for label, kind in (("a", "circle"), ("B", "square"), ("junk", "circle")):
                for i in range(10):
                    imwrite_unicode(src / label / f"img{i}.jpg", shape_image(kind, seed=i))
            summary = prepare_dataset.prepare(src, train, test, test_ratio=0.2, seed=1)
            self.assertEqual(set(summary), {"A", "B"})          # 'junk' skipped, 'a' -> 'A'
            self.assertEqual(len(dataset.list_images(train / "A")), 8)
            self.assertEqual(len(dataset.list_images(test / "A")), 2)
            self.assertEqual(len(dataset.list_images(test / "B")), 2)
            img = dataset.list_images(train / "B")[0]
            from utils.preprocessing import imread_unicode, is_binary_image
            self.assertTrue(is_binary_image(imread_unicode(img)))


class EvaluationTests(unittest.TestCase):
    def test_confusion_matrix_and_metrics(self):
        y_true = [0, 0, 0, 1, 1, 2]
        y_pred = [0, 0, 1, 1, 1, 0]
        matrix = evaluation.confusion_matrix(y_true, y_pred, 3)
        self.assertEqual(matrix.tolist(), [[2, 1, 0], [0, 2, 0], [1, 0, 0]])
        m = evaluation.compute_metrics(matrix, ["A", "B", "C"])
        self.assertAlmostEqual(m["accuracy"], 4 / 6)
        a, b, c = m["per_class"]
        self.assertAlmostEqual(a["precision"], 2 / 3)
        self.assertAlmostEqual(a["recall"], 2 / 3)
        self.assertAlmostEqual(b["precision"], 2 / 3)
        self.assertAlmostEqual(b["recall"], 1.0)
        self.assertEqual(c["f1"], 0.0)
        self.assertIn("Overall accuracy", evaluation.format_report(m))

    def test_plots_are_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            matrix = evaluation.confusion_matrix([0, 1, 1], [0, 1, 0], 2)
            evaluation.save_confusion_matrix_png(matrix, ["A", "B"], Path(tmp) / "cm.png")
            history = {"loss": [1, .5], "val_loss": [1.1, .6], "accuracy": [.5, .8],
                       "val_accuracy": [.4, .7]}
            evaluation.save_training_curves_png(history, Path(tmp) / "curves.png")
            self.assertGreater((Path(tmp) / "cm.png").stat().st_size, 1000)
            self.assertGreater((Path(tmp) / "curves.png").stat().st_size, 1000)


class PredictorTests(unittest.TestCase):
    def test_predictor_with_stub_model(self):
        predictor = SignPredictor(model=StubModel(), labels=["A", "B", "C"])
        pred = predictor.predict_roi(shape_image("circle"))
        self.assertEqual(pred.label, "B")
        self.assertAlmostEqual(pred.confidence, 0.9, places=5)
        self.assertEqual(pred.top_k(2)[0][0], "B")
        self.assertEqual(pred.processed.shape, (config.IMAGE_SIZE, config.IMAGE_SIZE))
        # colour photo and already-binary image both work
        self.assertEqual(predictor.predict_image(shape_image("square")).label, "B")
        self.assertEqual(predictor.predict_image(pred.processed).label, "B")

    def test_label_count_mismatch_is_detected(self):
        with self.assertRaises(ValueError):
            SignPredictor(model=StubModel(), labels=["A", "B"])

    def test_missing_model_gives_friendly_error(self):
        from utils.predictor import ModelNotFoundError
        with self.assertRaises(ModelNotFoundError):
            SignPredictor(model_path="nope.keras", labels_path="nope.json")

    def test_smoother(self):
        s = PredictionSmoother(window=5, threshold=0.6)
        for _ in range(3):
            label, conf = s.update("A", 0.9)
        self.assertEqual(label, "A")
        self.assertAlmostEqual(conf, 0.9)
        # low confidence frames flood the window -> uncertain
        for _ in range(5):
            label, _ = s.update("B", 0.3)
        self.assertIsNone(label)
        # no majority -> uncertain
        s.reset()
        results = [s.update(l, 0.9)[0] for l in ["A", "B", "C", "D"]]
        self.assertIsNone(results[-1])
        # confidence reported belongs to the winning label only
        s.reset()
        for l, c in [("A", 0.8), ("B", 0.99), ("A", 1.0)]:
            label, conf = s.update(l, c)
        self.assertEqual(label, "A")
        self.assertAlmostEqual(conf, 0.9)


if __name__ == "__main__":
    unittest.main()
