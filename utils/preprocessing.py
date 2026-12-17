"""
Image acquisition helpers, preprocessing and hand segmentation.

This implements the "Pre-processing -> Segmentation -> Hand region" part of the
flow chart in the project report (Fig 3.1.2). The output of this module is a
128x128 black-and-white image: BLACK hand on a WHITE background, exactly like
the "After Image Processing" picture in the report.

Steps:
  1. crop the region of interest to a square
  2. resize to IMAGE_SIZE x IMAGE_SIZE
  3. convert to grayscale
  4. Gaussian blur (removes camera noise)
  5. Otsu thresholding (separates hand from background)
  6. make the hand black / background white (automatic polarity)
  7. morphological clean-up and removal of tiny noise blobs
"""
from pathlib import Path

import cv2
import numpy as np

import config


# ----------------------------------------------------------------------------
# Region of interest
# ----------------------------------------------------------------------------
def get_roi_box(frame_shape, size=None, position=None):
    """Return (x1, y1, x2, y2) of the square region of interest in a frame."""
    height, width = frame_shape[:2]
    size = size or config.ROI_SIZE
    position = position or config.ROI_POSITION
    margin = config.ROI_MARGIN
    box = int(min(size, height - 2 * margin, width - 2 * margin))
    box = max(box, 16)

    if position == "right":
        x1 = max(width - margin - box, 0)
    elif position == "left":
        x1 = margin
    else:
        x1 = (width - box) // 2
    y1 = max((height - box) // 2, 0)
    return x1, y1, x1 + box, y1 + box


def center_square_crop(image):
    """Crop the largest centred square out of an image."""
    height, width = image.shape[:2]
    side = min(height, width)
    top = (height - side) // 2
    left = (width - side) // 2
    return image[top:top + side, left:left + side]


# ----------------------------------------------------------------------------
# Segmentation
# ----------------------------------------------------------------------------
def _fix_polarity(binary):
    """Make sure the background is white (255) and the hand is black (0).

    The border pixels of the region of interest are assumed to be background.
    """
    border = np.concatenate([binary[0, :], binary[-1, :], binary[:, 0], binary[:, -1]])
    if border.mean() < 127.5:
        binary = 255 - binary
    return binary


def _remove_small_blobs(binary):
    """Remove tiny black noise blobs; keep the hand (and its separate fingers)."""
    hand = (binary == 0).astype(np.uint8)  # hand pixels = 1
    count, labels, stats, _ = cv2.connectedComponentsWithStats(hand, connectivity=8)
    if count <= 1:
        return binary
    areas = stats[1:, cv2.CC_STAT_AREA]
    min_area = max(int(config.MIN_COMPONENT_FRACTION * binary.size), 1)
    keep = np.zeros(count, dtype=bool)
    keep[1:] = areas >= min_area
    if not keep.any():                      # never throw everything away
        keep[1 + int(np.argmax(areas))] = True
    cleaned = np.where(keep[labels], 0, 255).astype(np.uint8)
    return cleaned


def segment_hand(image, blur_kernel=None):
    """Turn a BGR (or gray) image into a binary hand silhouette (hand=0, bg=255)."""
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    kernel_size = blur_kernel or config.BLUR_KERNEL
    if kernel_size % 2 == 0:
        kernel_size += 1
    blurred = cv2.GaussianBlur(gray, (kernel_size, kernel_size), 0)

    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    binary = _fix_polarity(binary)

    morph = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, morph)    # fills pin-holes in the hand
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, morph)   # removes speckles in background
    return _remove_small_blobs(binary)


def preprocess_roi(roi_bgr, size=None):
    """Full preprocessing of a cropped colour region -> binary IMAGE_SIZE image."""
    if roi_bgr is None or roi_bgr.size == 0:
        raise ValueError("Empty image given to preprocess_roi().")
    size = size or config.IMAGE_SIZE
    square = center_square_crop(roi_bgr)
    resized = cv2.resize(square, (size, size), interpolation=cv2.INTER_AREA)
    return segment_hand(resized)


# ----------------------------------------------------------------------------
# Already-binary images (e.g. images taken from data/test)
# ----------------------------------------------------------------------------
def is_binary_image(image, tolerance=0.97):
    """True if (almost) every pixel is pure black or pure white."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    extreme = (gray <= 10) | (gray >= 245)
    return float(extreme.mean()) >= tolerance


def prepare_binary(image, size=None):
    """Resize an already-binary image and make it black-hand-on-white."""
    size = size or config.IMAGE_SIZE
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    gray = center_square_crop(gray)
    gray = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    return _fix_polarity(binary)


def to_model_input(binary):
    """Binary image (H, W) -> float32 array of shape (1, H, W, 1), values 0..255.

    The model contains its own Rescaling(1/255) layer, so we do NOT divide here.
    """
    return binary.astype("float32")[np.newaxis, :, :, np.newaxis]


# ----------------------------------------------------------------------------
# File input/output that also works with Windows paths containing spaces/unicode
# ----------------------------------------------------------------------------
def imread_unicode(path, flags=cv2.IMREAD_COLOR):
    """Read an image; returns None if the file cannot be read."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, flags)


def imwrite_unicode(path, image):
    """Write an image (format chosen from the file extension). Returns True/False."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buffer = cv2.imencode(path.suffix or ".png", image)
    if not ok:
        return False
    buffer.tofile(str(path))
    return True
