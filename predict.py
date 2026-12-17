"""
Command-line prediction (no GUI). Useful for quick tests.

    python predict.py --image path\\to\\hand.png
    python predict.py --video path\\to\\clip.mp4
    python predict.py --webcam                 (press q or ESC to quit)
"""
import argparse
import sys

import cv2

import config
from utils.predictor import ModelNotFoundError, PredictionSmoother, SignPredictor
from utils.preprocessing import get_roi_box, imread_unicode, preprocess_roi


def run_stream(predictor, capture, mirror, title):
    smoother = PredictionSmoother()
    frame_no = 0
    text = "..."
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if mirror:
            frame = cv2.flip(frame, 1)
        x1, y1, x2, y2 = get_roi_box(frame.shape)
        binary = preprocess_roi(frame[y1:y2, x1:x2])
        frame_no += 1
        if frame_no % config.PREDICT_EVERY_N_FRAMES == 0:
            pred = predictor.predict_binary(binary)
            label, conf = smoother.update(pred.label, pred.confidence)
            text = f"{label}  {conf * 100:.1f}%" if label else "Uncertain"
        cv2.rectangle(frame, (x1, y1), (x2, y2), config.ROI_COLOR_BGR, 2)
        cv2.putText(frame, f"Prediction: {text}", (10, 35), cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, (0, 200, 0), 2)
        cv2.imshow(title, frame)
        cv2.imshow("Processed (CNN input)", cv2.resize(binary, (256, 256),
                                                        interpolation=cv2.INTER_NEAREST))
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            break
        if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
            break
    capture.release()
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Predict sign language characters.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image", help="path to an image file")
    group.add_argument("--video", help="path to a video file")
    group.add_argument("--webcam", action="store_true", help="use the webcam")
    args = parser.parse_args()

    try:
        predictor = SignPredictor()
    except ModelNotFoundError as exc:
        print("ERROR:", exc)
        return 1

    if args.image:
        image = imread_unicode(args.image)
        if image is None:
            print(f"ERROR: could not read the image '{args.image}'.")
            return 1
        pred = predictor.predict_image(image)
        print(f"Predicted sign: {pred.label}   confidence: {pred.confidence * 100:.1f}%")
        print("Top 3:", ", ".join(f"{l} {c * 100:.1f}%" for l, c in pred.top_k(3)))
        if pred.confidence < config.CONFIDENCE_THRESHOLD:
            print("(low confidence - the image may not be a clear, well-segmented hand sign)")
        return 0

    if args.video:
        capture = cv2.VideoCapture(args.video)
        mirror = False
    else:
        if sys.platform.startswith("win"):
            capture = cv2.VideoCapture(config.CAMERA_INDEX, cv2.CAP_DSHOW)
            if not capture.isOpened():
                capture.release()
                capture = cv2.VideoCapture(config.CAMERA_INDEX)
        else:
            capture = cv2.VideoCapture(config.CAMERA_INDEX)
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)
        mirror = True
    if not capture.isOpened():
        print("ERROR: could not open the video source (camera busy, wrong CAMERA_INDEX, or bad file).")
        return 1
    run_stream(predictor, capture, mirror, "Sign Language Recognition")
    return 0


if __name__ == "__main__":
    sys.exit(main())
