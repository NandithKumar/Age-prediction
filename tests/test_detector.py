"""
test_detector.py — Unit tests for Age & Gender Detection modules
Author: Paladugu Nandith Kumar
"""

import unittest
import numpy as np
import cv2
from src.utils import (
    compute_edge_density, get_age_category,
    get_confidence_label
)


class TestUtils(unittest.TestCase):

    def test_edge_density_returns_float(self):
        dummy = np.zeros((100, 100, 3), dtype=np.uint8)
        density = compute_edge_density(dummy)
        self.assertIsInstance(density, float)
        self.assertGreaterEqual(density, 0.0)
        self.assertLessEqual(density, 1.0)

    def test_age_category_young_adult(self):
        self.assertEqual(get_age_category("(21-24)"), "Young Adult")

    def test_age_category_senior(self):
        self.assertEqual(get_age_category("(60-100)"), "Senior")

    def test_age_category_child(self):
        self.assertEqual(get_age_category("(4-6)"), "Child")

    def test_confidence_label_high(self):
        self.assertEqual(get_confidence_label(90.0), "High Confidence")

    def test_confidence_label_medium(self):
        self.assertEqual(get_confidence_label(70.0), "Medium Confidence")

    def test_confidence_label_low(self):
        self.assertEqual(get_confidence_label(40.0), "Low Confidence")


class TestEdgeDensityWithRealImage(unittest.TestCase):

    def test_edge_density_with_gradient(self):
        # Image with clear edges should have higher density
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        cv2.rectangle(img, (20, 20), (80, 80), (255, 255, 255), 2)
        density = compute_edge_density(img)
        self.assertGreater(density, 0.0)


if __name__ == "__main__":
    unittest.main()
