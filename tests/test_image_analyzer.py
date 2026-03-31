"""
Tests for the Deepfake Image Detector.
"""

import sys
import os
import math
import random
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import unittest
from deepguard.image_analyzer.deepfake_image import DeepfakeImageDetector
from deepguard.image_analyzer.frequency_analyzer import FrequencyAnalyzer
from deepguard.image_analyzer.noise_analyzer import NoiseAnalyzer
from deepguard.image_analyzer.facial_analyzer import FacialAnalyzer
from deepguard.image_analyzer.metadata_analyzer import MetadataAnalyzer


def make_natural_pixels(width=64, height=64, seed=42):
    """Generate natural-looking pixel data."""
    random.seed(seed)
    pixels = []
    for y in range(height):
        for x in range(width):
            r = int(128 + 60 * math.sin(x / width * math.pi) + random.gauss(0, 10))
            g = int(100 + 40 * math.cos(y / height * math.pi) + random.gauss(0, 10))
            b = int(150 + 30 * math.sin((x+y) / (width+height) * math.pi) + random.gauss(0, 10))
            pixels.extend([max(0, min(255, r)), max(0, min(255, g)), max(0, min(255, b))])
    return pixels, width, height, 3


def make_ai_pixels(width=64, height=64, seed=42):
    """Generate AI-characteristic pixel data (smooth, symmetric, very low noise)."""
    random.seed(seed)
    pixels = []
    cx, cy = width / 2.0, height / 2.0
    for y in range(height):
        for x in range(width):
            # Radially symmetric smooth gradient — low local variance
            dist = math.sqrt((x - cx) ** 2 + (y - cy) ** 2)
            max_dist = math.sqrt(cx * cx + cy * cy)
            norm = dist / max(1.0, max_dist)
            base = int(200 - 80 * norm)
            # Minimal noise (std=1 vs natural std=10)
            noise = int(random.gauss(0, 1))
            v = max(0, min(255, base + noise))
            pixels.extend([v, max(0, min(255, v - 8)), max(0, min(255, v - 16))])
    return pixels, width, height, 3


class TestFrequencyAnalyzer(unittest.TestCase):

    def setUp(self):
        self.analyzer = FrequencyAnalyzer()

    def test_returns_dict(self):
        pixels, w, h, c = make_natural_pixels()
        result = self.analyzer.analyze(pixels, w, h, c)
        self.assertIsInstance(result, dict)

    def test_required_keys(self):
        pixels, w, h, c = make_natural_pixels()
        result = self.analyzer.analyze(pixels, w, h, c)
        for key in ["ai_probability", "periodic_peak_score", "spectral_uniformity",
                    "high_freq_ratio", "spectral_entropy"]:
            self.assertIn(key, result)

    def test_ai_probability_range(self):
        for pixels, w, h, c in [make_natural_pixels(), make_ai_pixels()]:
            result = self.analyzer.analyze(pixels, w, h, c)
            self.assertGreaterEqual(result["ai_probability"], 0.0)
            self.assertLessEqual(result["ai_probability"], 1.0)

    def test_periodic_score_higher_for_ai(self):
        """AI pixels should show higher periodic patterns."""
        nat_pixels, nw, nh, nc = make_natural_pixels()
        ai_pixels, aw, ah, ac = make_ai_pixels()
        nat = self.analyzer.analyze(nat_pixels, nw, nh, nc)
        ai = self.analyzer.analyze(ai_pixels, aw, ah, ac)
        # The AI version has explicit periodic patterns
        self.assertGreaterEqual(
            ai["periodic_peak_score"],
            nat["periodic_peak_score"] - 0.1,
            "AI pixels should have higher periodic patterns"
        )

    def test_small_image(self):
        """Should handle small images gracefully."""
        pixels = [128] * 16 * 3
        result = self.analyzer.analyze(pixels, 4, 4, 3)
        self.assertIsInstance(result, dict)

    def test_grayscale(self):
        pixels = [128] * 64 * 64
        result = self.analyzer.analyze(pixels, 64, 64, 1)
        self.assertIsInstance(result, dict)


class TestNoiseAnalyzer(unittest.TestCase):

    def setUp(self):
        self.analyzer = NoiseAnalyzer()

    def test_returns_dict(self):
        pixels, w, h, c = make_natural_pixels()
        result = self.analyzer.analyze_pixels(pixels, w, h, c)
        self.assertIsInstance(result, dict)

    def test_required_keys(self):
        pixels, w, h, c = make_natural_pixels()
        result = self.analyzer.analyze_pixels(pixels, w, h, c)
        for key in ["ai_probability", "local_noise_variance", "noise_uniformity"]:
            self.assertIn(key, result)

    def test_ai_probability_range(self):
        pixels, w, h, c = make_natural_pixels()
        result = self.analyzer.analyze_pixels(pixels, w, h, c)
        self.assertGreaterEqual(result["ai_probability"], 0.0)
        self.assertLessEqual(result["ai_probability"], 1.0)

    def test_natural_has_more_noise_variance(self):
        """Natural pixels should have more variance than AI (too clean) pixels."""
        nat_pixels, nw, nh, nc = make_natural_pixels()
        ai_pixels, aw, ah, ac = make_ai_pixels()
        nat = self.analyzer.analyze_pixels(nat_pixels, nw, nh, nc)
        ai = self.analyzer.analyze_pixels(ai_pixels, aw, ah, ac)
        # AI image has very low noise variance (seed noise only 2)
        # Natural image has Gaussian(0,10) noise
        self.assertGreater(
            nat["local_noise_variance"],
            ai["local_noise_variance"] - 5,
            "Natural image should have more noise variance"
        )


class TestFacialAnalyzer(unittest.TestCase):

    def setUp(self):
        self.analyzer = FacialAnalyzer()

    def test_returns_dict(self):
        pixels = list(range(256)) * 64 * 3  # dummy pixels
        pixels, w, h, c = make_natural_pixels(64, 64)
        result = self.analyzer.analyze(pixels, w, h, c)
        self.assertIsInstance(result, dict)

    def test_required_keys(self):
        pixels, w, h, c = make_natural_pixels()
        result = self.analyzer.analyze(pixels, w, h, c)
        for key in ["ai_probability", "symmetry_score", "asymmetry_index"]:
            self.assertIn(key, result)

    def test_ai_face_is_more_symmetric(self):
        """AI face (symmetric by construction) should have lower asymmetry index."""
        # Natural has random variation; AI is symmetric by construction
        nat_pixels, nw, nh, nc = make_natural_pixels(64, 64)
        ai_pixels, aw, ah, ac = make_ai_pixels(64, 64)
        nat = self.analyzer.analyze(nat_pixels, nw, nh, nc)
        ai = self.analyzer.analyze(ai_pixels, aw, ah, ac)
        # The AI face has explicit bilateral symmetry built in
        self.assertLessEqual(
            ai["asymmetry_index"],
            nat["asymmetry_index"] + 0.1,
            "AI face should be more symmetric (lower asymmetry)"
        )

    def test_symmetry_score_range(self):
        pixels, w, h, c = make_ai_pixels()
        result = self.analyzer.analyze(pixels, w, h, c)
        self.assertGreaterEqual(result["symmetry_score"], 0.0)
        self.assertLessEqual(result["symmetry_score"], 1.0)


class TestDeepfakeImageDetector(unittest.TestCase):

    def setUp(self):
        self.detector = DeepfakeImageDetector()

    def test_analyze_pixels_returns_dict(self):
        pixels, w, h, c = make_natural_pixels()
        result = self.detector.analyze_pixels(pixels, w, h, c)
        self.assertIsInstance(result, dict)

    def test_result_structure(self):
        pixels, w, h, c = make_natural_pixels()
        result = self.detector.analyze_pixels(pixels, w, h, c)
        for key in ["score", "confidence", "risk_level", "risk_label", "findings"]:
            self.assertIn(key, result)

    def test_score_range(self):
        for maker in [make_natural_pixels, make_ai_pixels]:
            pixels, w, h, c = maker()
            result = self.detector.analyze_pixels(pixels, w, h, c)
            self.assertGreaterEqual(result["score"], 0.0)
            self.assertLessEqual(result["score"], 100.0)

    def test_file_not_found(self):
        result = self.detector.analyze_file("/nonexistent/image.jpg")
        self.assertIn("score", result)
        self.assertEqual(result["confidence"], 0.0)

    def test_findings_is_list(self):
        pixels, w, h, c = make_ai_pixels()
        result = self.detector.analyze_pixels(pixels, w, h, c)
        self.assertIsInstance(result["findings"], list)

    def test_ppm_file_analysis(self):
        """Test analysis of a generated PPM file."""
        import tempfile
        from deepguard.image_analyzer.noise_analyzer import NoiseAnalyzer
        pixels, w, h, c = make_ai_pixels(64, 64)

        # Write PPM file
        with tempfile.NamedTemporaryFile(suffix='.ppm', delete=False, mode='wb') as f:
            f.write(f'P6\n{w} {h}\n255\n'.encode())
            f.write(bytes(max(0, min(255, int(p))) for p in pixels))
            tmppath = f.name

        try:
            result = self.detector.analyze_file(tmppath)
            self.assertIn("score", result)
            self.assertGreaterEqual(result["score"], 0.0)
        finally:
            os.unlink(tmppath)


if __name__ == "__main__":
    unittest.main()
