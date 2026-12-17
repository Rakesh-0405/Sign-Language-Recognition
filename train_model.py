"""
Train the CNN (report: "the training phase") and evaluate it on data/test.

    python train_model.py
    python train_model.py --epochs 40 --batch-size 64

Outputs
    models/sign_cnn.keras             the trained network
    models/labels.json                class names in the network's output order
    outputs/training_curves.png       accuracy / loss graphs
    outputs/classification_report.txt precision, recall, F1 and overall test accuracy
    outputs/confusion_matrix.png
    outputs/metrics.json
All numbers are measured on YOUR images; none are pre-filled.
"""
import argparse
import json
import sys
from pathlib import Path

import config
from utils.dataset import (DatasetError, load_test_dataset, load_train_val_datasets,
                           validate_test_dir, validate_train_dir)


def run_training(train_dir=None, test_dir=None, model_path=None, labels_path=None,
                 output_dir=None, epochs=None, batch_size=None, augment=None):
    train_dir = Path(train_dir or config.TRAIN_DIR)
    validate_train_dir(train_dir)      # friendly errors first, before the slow TensorFlow import

    import tensorflow as tf
    from tensorflow import keras
    from utils import evaluation
    from utils.model_builder import build_augmenter, build_cnn

    test_dir = Path(test_dir or config.TEST_DIR)
    model_path = Path(model_path or config.MODEL_PATH)
    labels_path = Path(labels_path or config.LABELS_PATH)
    output_dir = Path(output_dir or config.OUTPUT_DIR)
    epochs = epochs or config.EPOCHS
    batch_size = batch_size or config.BATCH_SIZE
    augment = config.USE_AUGMENTATION if augment is None else augment

    tf.keras.utils.set_random_seed(config.SEED)

    train_ds, val_ds, class_names = load_train_val_datasets(train_dir, batch_size=batch_size)
    print("\nClasses found (%d): %s" % (len(class_names), ", ".join(class_names)))

    autotune = tf.data.AUTOTUNE
    if augment:
        augmenter = build_augmenter()
        train_ds = train_ds.map(lambda x, y: (augmenter(x, training=True), y),
                                num_parallel_calls=autotune)
    train_ds = train_ds.prefetch(autotune)
    val_ds = val_ds.cache().prefetch(autotune)

    model = build_cnn(len(class_names))
    model.summary()

    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5),
    ]
    history = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save(str(model_path))                      # best weights were restored by EarlyStopping
    labels_path.write_text(json.dumps(class_names, indent=2), encoding="utf-8")
    (output_dir / "history.json").write_text(json.dumps(history.history, indent=2), encoding="utf-8")
    evaluation.save_training_curves_png(history.history, output_dir / "training_curves.png")

    val_loss, val_acc = model.evaluate(val_ds, verbose=0)
    print(f"\nValidation accuracy : {val_acc * 100:.2f}%   (validation loss {val_loss:.4f})")
    print(f"Saved model         : {model_path}")
    print(f"Saved class labels  : {labels_path}")

    test_metrics = None
    try:
        validate_test_dir(test_dir, class_names)
        test_ds = load_test_dataset(test_dir, class_names, batch_size=batch_size)
        test_metrics, report = evaluation.evaluate_and_save(model, test_ds, class_names, output_dir)
        print("\n=== TEST SET RESULTS (images in data/test) ===")
        print(report)
        print(f"\nReports saved in: {output_dir}")
    except DatasetError as exc:
        print("\nTest evaluation skipped:", exc)
        print("Add test images (python capture_data.py, press 2) and run: python evaluate.py")

    print("\nNote: accuracy is measured on your own dataset only. Test images should come from "
          "different moments/backgrounds than the training images for an honest result.")
    return {"validation_accuracy": float(val_acc), "test_metrics": test_metrics}


def main():
    parser = argparse.ArgumentParser(description="Train the sign language CNN.")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--no-augment", action="store_true", help="turn off data augmentation")
    args = parser.parse_args()
    try:
        run_training(epochs=args.epochs, batch_size=args.batch_size,
                     augment=False if args.no_augment else None)
    except DatasetError as exc:
        print("\nERROR:", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
