"""Tiny synthetic images used ONLY for testing the software pipeline.
They are simple shapes, NOT real sign-language hands."""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def shape_image(kind, size=200, hand_dark=True, seed=0):
    """Draw a filled shape ('circle', 'square', 'triangle') on a plain background.
    hand_dark=True -> dark shape on light background, otherwise the reverse."""
    rng = np.random.default_rng(seed)
    fg, bg = (40, 40, 40), (225, 225, 225)
    if not hand_dark:
        fg, bg = bg, fg
    image = np.full((size, size, 3), bg, dtype=np.uint8)
    jitter = int(rng.integers(-8, 9))
    c = size // 2 + jitter
    r = size // 4
    if kind == "circle":
        cv2.circle(image, (c, c), r, fg, -1)
    elif kind == "square":
        cv2.rectangle(image, (c - r, c - r), (c + r, c + r), fg, -1)
    elif kind == "triangle":
        pts = np.array([[c, c - r], [c - r, c + r], [c + r, c + r]], dtype=np.int32)
        cv2.fillPoly(image, [pts], fg)
    else:
        raise ValueError(kind)
    noise = rng.normal(0, 4, image.shape)
    return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)
