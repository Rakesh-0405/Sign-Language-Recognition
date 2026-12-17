"""
Measure the accuracy of the trained model on the test images (data/test).

    python evaluate.py

Prints overall accuracy plus precision / recall / F1 for each letter and saves
outputs/confusion_matrix.png, outputs/classification_report.txt, outputs/metrics.json
"""
import json
import sys

import config
from utils.dataset import DatasetError, load_test_dataset


def main():
    if not config.MODEL_PATH.exists() or not config.LABELS_PATH.exists():
        print("ERROR: no trained model found. Run:  python train_model.py")
        return 1
    import tensorflow as tf
    from utils import evaluation

    class_names = json.loads(config.LABELS_PATH.read_text(encoding="utf-8"))
    try:
        test_ds = load_test_dataset(config.TEST_DIR, class_names)
    except DatasetError as exc:
        print("ERROR:", exc)
        print("Capture test images with capture_data.py (press 2) or run prepare_dataset.py.")
        return 1

    model = tf.keras.models.load_model(str(config.MODEL_PATH), compile=False)
    _, report = evaluation.evaluate_and_save(model, test_ds, class_names, config.OUTPUT_DIR)
    print(report)
    print(f"\nFiles saved in: {config.OUTPUT_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
