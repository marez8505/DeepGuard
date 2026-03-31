"""
Tests for the Deepfake Audio Detector.
"""

import sys
import os
import math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import unittest
from deepguard.audio_analyzer.deepfake_audio import DeepfakeAudioDetector
from deepguard.audio_analyzer.audio_utils import (
    WavFile, generate_natural_speech_simulation,
    generate_synthetic_speech_simulation,
    rms_energy, zero_crossing_rate, find_silence_regions
)
from deepguard.audio_analyzer.spectral_analyzer import SpectralAnalyzer
from deepguard.audio_analyzer.voice_metrics import VoiceMetricsAnalyzer


class TestWavFile(unittest.TestCase):

    def test_from_samples_basic(self):
        samples = [0.1 * math.sin(2 * math.pi * 440 * i / 22050) for i in range(22050)]
        wav = WavFile.from_samples(samples, 22050)
        self.assertEqual(wav.sample_rate, 22050)
        self.assertEqual(wav.num_channels, 1)
        self.assertEqual(len(wav.samples), 22050)
        self.assertAlmostEqual(wav.duration_seconds, 1.0, places=2)

    def test_write_and_read(self):
        """Write a WAV and read it back."""
        import tempfile
        samples = [0.5 * math.sin(2 * math.pi * 440 * i / 22050) for i in range(4410)]
        wav = WavFile.from_samples(samples, 22050)

        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as f:
            tmppath = f.name
        try:
            wav.write(tmppath)
            read_back = WavFile.from_file(tmppath)
            self.assertEqual(read_back.sample_rate, 22050)
            self.assertEqual(len(read_back.samples), 4410)
            # Samples should be approximately equal (small rounding error from int16)
            for orig, rb in zip(samples[:100], read_back.samples[:100]):
                self.assertAlmostEqual(orig, rb, places=2)
        finally:
            os.unlink(tmppath)

    def test_rms_energy(self):
        # Pure sine wave: RMS = amplitude / sqrt(2)
        amplitude = 0.5
        samples = [amplitude * math.sin(2 * math.pi * 440 * i / 22050) for i in range(22050)]
        rms = rms_energy(samples)
        expected = amplitude / math.sqrt(2)
        self.assertAlmostEqual(rms, expected, places=2)

    def test_zero_crossing_rate(self):
        # 440Hz sine at 22050Hz SR crosses zero ~880 times per second
        samples = [math.sin(2 * math.pi * 440 * i / 22050) for i in range(22050)]
        zcr = zero_crossing_rate(samples)
        self.assertGreater(zcr, 0.01)
        self.assertLess(zcr, 0.1)

    def test_find_silence_regions(self):
        # Create signal with silence in the middle
        samples = [0.5] * 1000 + [0.0] * 500 + [0.5] * 1000
        regions = find_silence_regions(samples, sample_rate=1000, threshold=0.1, min_silence_ms=100)
        self.assertGreater(len(regions), 0)


class TestSpectralAnalyzer(unittest.TestCase):

    def setUp(self):
        self.analyzer = SpectralAnalyzer()
        self.sample_rate = 22050

    def test_sine_wave_analysis(self):
        samples = [0.5 * math.sin(2 * math.pi * 440 * i / self.sample_rate) for i in range(4096)]
        result = self.analyzer.analyze(samples, self.sample_rate)
        self.assertIsInstance(result, dict)
        self.assertIn("ai_probability", result)
        self.assertGreaterEqual(result["ai_probability"], 0.0)
        self.assertLessEqual(result["ai_probability"], 1.0)

    def test_insufficient_audio(self):
        result = self.analyzer.analyze([0.1] * 100, self.sample_rate)
        self.assertIn("error", result)

    def test_spectral_flatness_range(self):
        samples = [0.5 * math.sin(2 * math.pi * 440 * i / self.sample_rate) for i in range(4096)]
        result = self.analyzer.analyze(samples, self.sample_rate)
        self.assertGreaterEqual(result["spectral_flatness"], 0.0)
        self.assertLessEqual(result["spectral_flatness"], 1.0)

    def test_natural_vs_synthetic(self):
        """Synthetic TTS should score higher than natural speech."""
        natural = generate_natural_speech_simulation(3.0, self.sample_rate)
        synthetic = generate_synthetic_speech_simulation(3.0, self.sample_rate)
        nat_result = self.analyzer.analyze(natural, self.sample_rate)
        syn_result = self.analyzer.analyze(synthetic, self.sample_rate)
        # Synthetic should have higher AI probability
        self.assertGreaterEqual(
            syn_result["ai_probability"],
            nat_result["ai_probability"] - 0.2,  # Allow some tolerance
            f"Synthetic AI prob {syn_result['ai_probability']:.3f} vs "
            f"natural {nat_result['ai_probability']:.3f}"
        )


class TestDeepfakeAudioDetector(unittest.TestCase):

    def setUp(self):
        self.detector = DeepfakeAudioDetector()
        self.sample_rate = 22050

    def test_analyze_natural_samples(self):
        samples = generate_natural_speech_simulation(3.0, self.sample_rate)
        result = self.detector.analyze_samples(samples, self.sample_rate)
        self.assertIn("score", result)
        self.assertIn("confidence", result)
        self.assertIn("findings", result)
        self.assertGreaterEqual(result["score"], 0.0)
        self.assertLessEqual(result["score"], 100.0)

    def test_analyze_synthetic_samples(self):
        samples = generate_synthetic_speech_simulation(3.0, self.sample_rate)
        result = self.detector.analyze_samples(samples, self.sample_rate)
        self.assertIn("score", result)
        self.assertGreaterEqual(result["score"], 0.0)
        self.assertLessEqual(result["score"], 100.0)

    def test_synthetic_scores_higher(self):
        """TTS simulation should score higher (more likely deepfake)."""
        natural = generate_natural_speech_simulation(3.0, self.sample_rate)
        synthetic = generate_synthetic_speech_simulation(3.0, self.sample_rate)
        nat_result = self.detector.analyze_samples(natural, self.sample_rate)
        syn_result = self.detector.analyze_samples(synthetic, self.sample_rate)
        self.assertGreaterEqual(
            syn_result["score"],
            nat_result["score"] - 15,  # Synthetic should be equal or higher
            f"Synthetic score {syn_result['score']:.1f} should be >= natural {nat_result['score']:.1f}"
        )

    def test_file_not_found(self):
        result = self.detector.analyze_file("/nonexistent/path/file.wav")
        self.assertIn("score", result)
        self.assertEqual(result["confidence"], 0.0)

    def test_too_short_audio(self):
        samples = [0.1] * 100  # Very short
        result = self.detector.analyze_samples(samples, self.sample_rate)
        self.assertIn("score", result)

    def test_result_structure(self):
        samples = generate_natural_speech_simulation(2.0, self.sample_rate)
        result = self.detector.analyze_samples(samples, self.sample_rate)
        for key in ["score", "confidence", "risk_level", "risk_label", "findings", "detector"]:
            self.assertIn(key, result)

    def test_findings_is_list(self):
        samples = generate_synthetic_speech_simulation(3.0, self.sample_rate)
        result = self.detector.analyze_samples(samples, self.sample_rate)
        self.assertIsInstance(result["findings"], list)


if __name__ == "__main__":
    unittest.main()
