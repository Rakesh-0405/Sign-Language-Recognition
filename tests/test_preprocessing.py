import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import config
from synthetic import shape_image
from utils import preprocessing as pp


class PreprocessingTests(unittest.TestCase):
    def test_output_is_binary_and_right_size(self):
        out = pp.preprocess_roi(shape_image("circle"))
        self.assertEqual(out.shape, (config.IMAGE_SIZE, config.IMAGE_SIZE))
        self.assertEqual(out.dtype, np.uint8)
        self.assertTrue(set(np.unique(out)).issubset({0, 255}))

    def test_hand_is_black_on_white_for_dark_hand_light_background(self):
        out = pp.preprocess_roi(shape_image("circle", hand_dark=True))
        centre = out[config.IMAGE_SIZE // 2, config.IMAGE_SIZE // 2]
        corner = out[2, 2]
        self.assertEqual(centre, 0)
        self.assertEqual(corner, 255)

    def test_polarity_is_corrected_for_light_hand_dark_background(self):
        out = pp.preprocess_roi(shape_image("circle", hand_dark=False))
        self.assertEqual(out[config.IMAGE_SIZE // 2, config.IMAGE_SIZE // 2], 0)
        self.assertEqual(out[2, 2], 255)

    def test_different_shapes_give_different_masks(self):
        a = pp.preprocess_roi(shape_image("circle"))
        b = pp.preprocess_roi(shape_image("square"))
        self.assertGreater(int((a != b).sum()), 100)

    def test_noise_blob_removed_but_main_shape_kept(self):
        img = shape_image("square", size=256)
        img[5:9, 5:9] = 0   # tiny dark speck in the corner
        out = pp.preprocess_roi(img)
        self.assertEqual(out[config.IMAGE_SIZE // 2, config.IMAGE_SIZE // 2], 0)
        self.assertEqual(out[3, 3], 255)

    def test_roi_box_inside_frame(self):
        for shape in [(480, 640, 3), (720, 1280, 3), (240, 320, 3)]:
            x1, y1, x2, y2 = pp.get_roi_box(shape)
            self.assertGreaterEqual(x1, 0)
            self.assertGreaterEqual(y1, 0)
            self.assertLessEqual(x2, shape[1])
            self.assertLessEqual(y2, shape[0])
            self.assertEqual(x2 - x1, y2 - y1)

    def test_model_input_shape_and_range(self):
        x = pp.to_model_input(pp.preprocess_roi(shape_image("triangle")))
        self.assertEqual(x.shape, (1, config.IMAGE_SIZE, config.IMAGE_SIZE, 1))
        self.assertEqual(x.dtype, np.float32)
        self.assertLessEqual(float(x.max()), 255.0)

    def test_binary_detection(self):
        binary = pp.preprocess_roi(shape_image("circle"))
        self.assertTrue(pp.is_binary_image(binary))
        self.assertFalse(pp.is_binary_image(shape_image("circle")))
        prepared = pp.prepare_binary(255 - binary)     # inverted input gets fixed
        self.assertEqual(prepared[2, 2], 255)

    def test_empty_image_raises(self):
        with self.assertRaises(ValueError):
            pp.preprocess_roi(np.zeros((0, 0, 3), dtype=np.uint8))

    def test_unicode_path_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "folder ñ é" / "image test.png"
            img = shape_image("square")
            self.assertTrue(pp.imwrite_unicode(path, img))
            back = pp.imread_unicode(path)
            self.assertIsNotNone(back)
            self.assertEqual(back.shape, img.shape)
            self.assertIsNone(pp.imread_unicode(Path(tmp) / "missing.png"))


if __name__ == "__main__":
    unittest.main()
