"""
Central configuration for the Sign Language Recognition (Characters) project.

Every script imports its settings from here, so if you want to change a folder,
the image size, the camera number, etc., this is the only file you need to edit.
"""
import os
import string
from pathlib import Path

# Hide TensorFlow's very chatty start-up messages. This MUST happen before
# TensorFlow is imported, which is why it lives in config.py (imported first).
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

# ----------------------------------------------------------------------------
# Folders and files
# ----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
TRAIN_DIR = DATA_DIR / "train"      # data/train/A, data/train/B, ...
TEST_DIR = DATA_DIR / "test"        # data/test/A,  data/test/B,  ...
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"   # graphs, confusion matrix, reports

MODEL_PATH = MODEL_DIR / "sign_cnn.keras"
LABELS_PATH = MODEL_DIR / "labels.json"

# ----------------------------------------------------------------------------
# Sign classes (the report's dataset has one folder per letter A-Z)
# ----------------------------------------------------------------------------
CLASSES = list(string.ascii_uppercase)

# ----------------------------------------------------------------------------
# Image / preprocessing settings
# ----------------------------------------------------------------------------
IMAGE_SIZE = 128            # every image becomes IMAGE_SIZE x IMAGE_SIZE pixels
BLUR_KERNEL = 5             # Gaussian blur size (odd number) used before thresholding
MIN_COMPONENT_FRACTION = 0.02   # tiny noise blobs smaller than this are removed

# ----------------------------------------------------------------------------
# Camera and region of interest (the blue square in the report)
# ----------------------------------------------------------------------------
CAMERA_INDEX = 0            # 0 = default webcam. Try 1 or 2 for an external camera.
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
ROI_SIZE = 300              # side of the blue square, in pixels
ROI_MARGIN = 20
ROI_POSITION = "right"      # "right", "left" or "center"
ROI_COLOR_BGR = (255, 0, 0)  # blue in OpenCV's BGR order
AUTO_CAPTURE_INTERVAL = 0.12   # seconds between images in auto-capture mode

# ----------------------------------------------------------------------------
# Training settings
# ----------------------------------------------------------------------------
BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 0.001
VALIDATION_SPLIT = 0.15     # part of data/train used to monitor training
SEED = 42
USE_AUGMENTATION = True
MIN_IMAGES_PER_CLASS = 20   # training refuses to start with fewer images

# ----------------------------------------------------------------------------
# Live prediction settings
# ----------------------------------------------------------------------------
CONFIDENCE_THRESHOLD = 0.60     # below this the app says "Uncertain"
SMOOTHING_WINDOW = 7            # number of recent frames that vote on the answer
PREDICT_EVERY_N_FRAMES = 2      # predict on every 2nd frame to keep the video smooth
