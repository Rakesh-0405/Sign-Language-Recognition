"""
Dataset generation with the webcam (report, Chapter 4.4 "Data Set Generation").

A blue square (the region of interest) is drawn on the live video. Put your hand
inside it, choose the letter, and save images. Each image is preprocessed
(grayscale -> blur -> threshold -> black hand on white background) and stored in

    data/train/<LETTER>/   or   data/test/<LETTER>/

Keys
    A-Z      choose the sign (letter) you are about to record
    1        save into the TRAIN set   (report: ~800 images per sign)
    2        save into the TEST set    (report: ~200 images per sign)
    SPACE    save one image
    ENTER    start / stop AUTO-capture (saves several images per second)
    ESC      quit
"""
import sys
import time

import cv2

import config
from utils.dataset import count_images_per_class, next_image_index
from utils.preprocessing import get_roi_box, imwrite_unicode, preprocess_roi


def open_camera(index):
    if sys.platform.startswith("win"):
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(index)
    else:
        cap = cv2.VideoCapture(index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)
    return cap


def save_sample(binary, split_dir, label):
    folder = split_dir / label
    number = next_image_index(folder, label)
    path = folder / f"{label}_{number:05d}.png"
    return path if imwrite_unicode(path, binary) else None


def main():
    camera = open_camera(config.CAMERA_INDEX)
    if not camera.isOpened():
        print("ERROR: Could not open the webcam.")
        print("  - Close other apps that use the camera (Zoom, Teams, Camera app).")
        print("  - Windows Settings > Privacy > Camera: allow desktop apps.")
        print("  - Try CAMERA_INDEX = 1 in config.py.")
        return 1

    mode = "train"
    label = None
    auto = False
    last_auto = 0.0
    message = ""
    window = "Dataset capture - press ESC to quit"
    cv2.namedWindow(window)

    print(__doc__)
    while True:
        ok, frame = camera.read()
        if not ok:
            print("ERROR: could not read a frame from the camera.")
            break
        frame = cv2.flip(frame, 1)
        x1, y1, x2, y2 = get_roi_box(frame.shape)
        roi = frame[y1:y2, x1:x2]
        binary = preprocess_roi(roi)

        split_dir = config.TRAIN_DIR if mode == "train" else config.TEST_DIR
        if auto and label and time.time() - last_auto >= config.AUTO_CAPTURE_INTERVAL:
            if save_sample(binary, split_dir, label):
                message = f"auto-saved {label} ({mode})"
            last_auto = time.time()

        display = frame.copy()
        cv2.rectangle(display, (x1, y1), (x2, y2), config.ROI_COLOR_BGR, 2)
        counts = count_images_per_class(split_dir)
        count_now = counts.get(label, 0) if label else 0
        lines = [
            f"MODE: {mode.upper()}   (1=train, 2=test)",
            f"SIGN: {label if label else '-'}   images saved: {count_now}",
            f"AUTO: {'ON' if auto else 'off'}   (ENTER toggles)",
            message,
        ]
        for i, text in enumerate(lines):
            cv2.putText(display, text, (10, 25 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 220, 255), 2)
        cv2.putText(display, "Letter=choose | SPACE=save | ENTER=auto | ESC=quit",
                    (10, display.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1)
        cv2.imshow(window, display)
        cv2.imshow("Processed image (what is saved)", cv2.resize(binary, (256, 256),
                                                                  interpolation=cv2.INTER_NEAREST))

        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break
        if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key == ord("1"):
            mode, message = "train", "saving to TRAIN set"
        elif key == ord("2"):
            mode, message = "test", "saving to TEST set"
        elif key == 13:
            if label:
                auto = not auto
                message = "auto-capture " + ("started" if auto else "stopped")
            else:
                message = "choose a letter first!"
        elif key == 32:
            if label:
                path = save_sample(binary, split_dir, label)
                message = f"saved {path.name}" if path else "ERROR saving image"
            else:
                message = "choose a letter first!"
        elif 0 < key < 128 and chr(key).upper() in config.CLASSES:
            label = chr(key).upper()
            auto = False
            message = f"selected sign {label}"

    camera.release()
    cv2.destroyAllWindows()
    print("\nImages per sign in the TRAIN set:", count_images_per_class(config.TRAIN_DIR))
    print("Images per sign in the TEST set :", count_images_per_class(config.TEST_DIR))
    return 0


if __name__ == "__main__":
    sys.exit(main())
