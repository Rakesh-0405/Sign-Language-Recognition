"""
Convert an EXISTING folder of sign images into this project's dataset format.

Use this if you downloaded an image dataset instead of (or in addition to)
capturing your own with capture_data.py. The source folder must contain one
sub-folder per sign, named after the letter:

    my_images/A/*.jpg   my_images/B/*.jpg  ...

Every image is preprocessed (grayscale, blur, threshold -> black hand on white)
and split randomly into data/train/<LETTER>/ and data/test/<LETTER>/.

Example:
    python prepare_dataset.py --source "C:\\Users\\me\\Downloads\\asl_alphabet_train" --max-per-class 1000
"""
import argparse
import random
import sys
from pathlib import Path

import config
from utils.dataset import list_images, next_image_index
from utils.preprocessing import imread_unicode, imwrite_unicode, preprocess_roi


def prepare(source, train_dir=None, test_dir=None, test_ratio=0.2,
            max_per_class=None, seed=None, classes=None):
    source = Path(source)
    train_dir = Path(train_dir or config.TRAIN_DIR)
    test_dir = Path(test_dir or config.TEST_DIR)
    classes = classes or config.CLASSES
    rng = random.Random(config.SEED if seed is None else seed)

    if not source.is_dir():
        raise FileNotFoundError(f"Source folder not found: {source}")

    summary = {}
    for folder in sorted(p for p in source.iterdir() if p.is_dir()):
        label = folder.name.strip().upper()
        if label not in classes:
            print(f"  skipping folder '{folder.name}' (not one of the configured classes)")
            continue
        files = list_images(folder)
        rng.shuffle(files)
        if max_per_class:
            files = files[:max_per_class]
        n_test = int(round(len(files) * test_ratio))
        test_files, train_files = files[:n_test], files[n_test:]

        saved = {"train": 0, "test": 0, "unreadable": 0}
        for split, split_files, split_dir in (("train", train_files, train_dir),
                                              ("test", test_files, test_dir)):
            out_folder = split_dir / label
            number = next_image_index(out_folder, label)
            for path in split_files:
                image = imread_unicode(path)
                if image is None:
                    saved["unreadable"] += 1
                    continue
                binary = preprocess_roi(image)
                if imwrite_unicode(out_folder / f"{label}_{number:05d}.png", binary):
                    number += 1
                    saved[split] += 1
        summary[label] = saved
        print(f"  {label}: {saved['train']} train, {saved['test']} test"
              + (f", {saved['unreadable']} unreadable" if saved["unreadable"] else ""))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True, help="folder with one sub-folder per letter")
    parser.add_argument("--test-ratio", type=float, default=0.2,
                        help="fraction of images that go to data/test (default 0.2)")
    parser.add_argument("--max-per-class", type=int, default=None,
                        help="use at most this many images per letter")
    args = parser.parse_args()

    print(f"Reading images from: {args.source}")
    try:
        summary = prepare(args.source, test_ratio=args.test_ratio, max_per_class=args.max_per_class)
    except FileNotFoundError as exc:
        print("ERROR:", exc)
        return 1
    if not summary:
        print("No matching class folders were found. Folders must be named A, B, C, ...")
        return 1
    print("Done. Next step: python train_model.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
