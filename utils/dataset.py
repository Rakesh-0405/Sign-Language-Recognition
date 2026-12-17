"""
Dataset helpers: counting images, validating folders and loading the data for
training. The folder layout follows the report:

    data/train/A/*.png ... data/train/Z/*.png     (about 800 images per sign in the report)
    data/test/A/*.png  ... data/test/Z/*.png      (about 200 images per sign in the report)
"""
from pathlib import Path

import config

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}


class DatasetError(Exception):
    """Raised with a beginner-friendly message when the dataset is not usable."""


def list_images(folder):
    folder = Path(folder)
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir()
                  if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def order_classes(names):
    """Sort class names: configured classes first (A..Z order), others alphabetically."""
    names = list(names)
    known = [c for c in config.CLASSES if c in names]
    other = sorted(n for n in names if n not in config.CLASSES)
    return known + other


def count_images_per_class(split_dir):
    """Return {class_name: number_of_images} for every sub-folder that has images."""
    split_dir = Path(split_dir)
    counts = {}
    if not split_dir.is_dir():
        return counts
    for sub in split_dir.iterdir():
        if sub.is_dir():
            n = len(list_images(sub))
            if n > 0:
                counts[sub.name] = n
    return {name: counts[name] for name in order_classes(counts)}


def next_image_index(folder, prefix):
    """Next free number for files named '<prefix>_00001.png' in a folder."""
    folder = Path(folder)
    highest = 0
    if folder.is_dir():
        for path in folder.iterdir():
            stem = path.stem
            if stem.startswith(prefix + "_"):
                tail = stem[len(prefix) + 1:]
                if tail.isdigit():
                    highest = max(highest, int(tail))
    return highest + 1


def validate_train_dir(train_dir=None, min_images=None):
    """Check the training folder; return {class: count}. Raise DatasetError if bad."""
    train_dir = Path(train_dir or config.TRAIN_DIR)
    min_images = config.MIN_IMAGES_PER_CLASS if min_images is None else min_images
    counts = count_images_per_class(train_dir)
    if not counts:
        raise DatasetError(
            f"No training images found in '{train_dir}'.\n"
            "Create the dataset first:\n"
            "  python capture_data.py                (record images with your webcam)\n"
            "  python prepare_dataset.py --source <folder>   (convert an existing image dataset)")
    if len(counts) < 2:
        raise DatasetError(
            f"Only one class ({list(counts)[0]}) has images. At least two different signs are needed.")
    too_few = {name: n for name, n in counts.items() if n < min_images}
    if too_few:
        detail = ", ".join(f"{k}: {v}" for k, v in too_few.items())
        raise DatasetError(
            f"These classes have fewer than {min_images} images -> {detail}.\n"
            "Capture more images (hundreds per sign give much better results).")
    return counts


def validate_test_dir(test_dir, class_names):
    """Return counts for the test folder or raise DatasetError if it is incomplete."""
    test_dir = Path(test_dir or config.TEST_DIR)
    counts = count_images_per_class(test_dir)
    if not counts:
        raise DatasetError(f"No test images found in '{test_dir}'.")
    missing = [c for c in class_names if c not in counts]
    extra = [c for c in counts if c not in class_names]
    if missing or extra:
        raise DatasetError(
            f"The test folder must contain exactly the same classes as the training folder.\n"
            f"  Missing in test: {missing}\n  Not in training: {extra}")
    return counts


def load_test_dataset(test_dir, class_names, batch_size=None, image_size=None):
    """Load data/test as an un-shuffled tf.data dataset (grayscale, 0..255 floats)."""
    import tensorflow as tf
    validate_test_dir(test_dir, class_names)
    return tf.keras.utils.image_dataset_from_directory(
        str(test_dir),
        labels="inferred",
        label_mode="int",
        class_names=list(class_names),
        color_mode="grayscale",
        batch_size=batch_size or config.BATCH_SIZE,
        image_size=(image_size or config.IMAGE_SIZE,) * 2,
        shuffle=False,
    )


def load_train_val_datasets(train_dir, validation_split=None, batch_size=None,
                            image_size=None, seed=None):
    """Load data/train and split off a validation part. Returns (train_ds, val_ds, class_names)."""
    import tensorflow as tf
    counts = validate_train_dir(train_dir)
    class_names = list(counts.keys())
    common = dict(
        labels="inferred",
        label_mode="int",
        class_names=class_names,
        color_mode="grayscale",
        batch_size=batch_size or config.BATCH_SIZE,
        image_size=(image_size or config.IMAGE_SIZE,) * 2,
        validation_split=validation_split if validation_split is not None else config.VALIDATION_SPLIT,
        seed=seed if seed is not None else config.SEED,
        shuffle=True,
    )
    train_ds = tf.keras.utils.image_dataset_from_directory(str(train_dir), subset="training", **common)
    val_ds = tf.keras.utils.image_dataset_from_directory(str(train_dir), subset="validation", **common)
    return train_ds, val_ds, class_names
