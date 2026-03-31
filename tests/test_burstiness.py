"""
Tests for the BurstinessAnalyzer.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import unittest
from deepguard.text_analyzer.burstiness_analyzer import BurstinessAnalyzer


class TestBurstinessAnalyzer(unittest.TestCase):

    def setUp(self):
        self.analyzer = BurstinessAnalyzer()

        # AI text: uniform, uses connectors, every sentence similar length
        self.uniform_text = """Furthermore, technology is important for society.
Additionally, digital innovation drives economic growth.
Moreover, advanced algorithms enhance system performance.
Consequently, organizations benefit from technology adoption.
Therefore, investment in technology is strategically vital.
Notably, digital transformation improves business outcomes.
Additionally, scalable solutions maximize operational efficiency.
Furthermore, integrated platforms streamline workflow processes."""

        # Human text: variable lengths, irregular structure
        self.bursty_text = """I got lost on my way to the dentist today.

Not metaphorically lost — actually lost, circling a parking garage for 20 minutes
because apparently the exit signs are suggestions, not directions. When I finally
got in, 40 minutes late, the receptionist just said "that happens a lot" with the
kind of calm resignation you only develop after watching people fail at parking
garages for years.

Dr. Martinez was nice about it. She's been my dentist for six years and has never
once made me feel bad about irregular flossing, which I think is the highest form
of professional grace. I got a filling. It took 15 minutes. Worth the parking debacle.
Probably."""

    def test_returns_dict(self):
        result = self.analyzer.analyze(self.uniform_text)
        self.assertIsInstance(result, dict)

    def test_required_keys(self):
        result = self.analyzer.analyze(self.uniform_text)
        for key in ["burstiness_score", "ai_probability", "sentence_metrics",
                    "punctuation_metrics", "opening_metrics"]:
            self.assertIn(key, result)

    def test_burstiness_score_range(self):
        for text in [self.uniform_text, self.bursty_text]:
            result = self.analyzer.analyze(text)
            self.assertGreaterEqual(result["burstiness_score"], 0.0)
            self.assertLessEqual(result["burstiness_score"], 1.0)

    def test_ai_probability_range(self):
        for text in [self.uniform_text, self.bursty_text]:
            result = self.analyzer.analyze(text)
            self.assertGreaterEqual(result["ai_probability"], 0.0)
            self.assertLessEqual(result["ai_probability"], 1.0)

    def test_uniform_text_has_low_burstiness(self):
        """Uniform text (AI) should have lower burstiness than human text."""
        uni = self.analyzer.analyze(self.uniform_text)
        bur = self.analyzer.analyze(self.bursty_text)
        self.assertLess(
            uni["burstiness_score"],
            bur["burstiness_score"],
            f"Uniform burstiness {uni['burstiness_score']:.3f} should be < "
            f"human burstiness {bur['burstiness_score']:.3f}"
        )

    def test_uniform_text_has_higher_ai_probability(self):
        """Uniform text should have higher AI probability."""
        uni = self.analyzer.analyze(self.uniform_text)
        bur = self.analyzer.analyze(self.bursty_text)
        self.assertGreater(
            uni["ai_probability"],
            bur["ai_probability"],
            "Uniform text should have higher AI probability"
        )

    def test_sentence_metrics_content(self):
        result = self.analyzer.analyze(self.uniform_text)
        metrics = result["sentence_metrics"]
        self.assertIn("mean_words_per_sentence", metrics)
        self.assertIn("std_words_per_sentence", metrics)
        self.assertIn("coefficient_of_variation", metrics)
        self.assertGreater(metrics["mean_words_per_sentence"], 0)

    def test_coefficient_of_variation_uniform(self):
        """Uniform text should have low CoV."""
        result = self.analyzer.analyze(self.uniform_text)
        cov = result["sentence_metrics"].get("coefficient_of_variation", 1.0)
        self.assertLess(cov, 0.35,
            f"Uniform text CoV {cov:.3f} should be < 0.35")

    def test_opening_diversity(self):
        """AI text starts with many connector words — check detection."""
        result = self.analyzer.analyze(self.uniform_text)
        ai_ratio = result["opening_metrics"].get("ai_connector_ratio", 0)
        # Uniform text starts with: Furthermore, Additionally, Moreover, Consequently...
        self.assertGreater(ai_ratio, 0.3,
            f"Expected high AI connector ratio, got {ai_ratio:.3f}")

    def test_short_text_no_crash(self):
        result = self.analyzer.analyze("Short text.")
        self.assertIsInstance(result, dict)
        self.assertIn("burstiness_score", result)

    def test_empty_text_no_crash(self):
        result = self.analyzer.analyze("")
        self.assertIsInstance(result, dict)

    def test_punctuation_metrics(self):
        result = self.analyzer.analyze(self.bursty_text)
        punct = result["punctuation_metrics"]
        self.assertIn("punctuation_diversity", punct)
        self.assertIn("punctuation_entropy", punct)
        self.assertGreaterEqual(punct["punctuation_diversity"], 0)
        self.assertLessEqual(punct["punctuation_diversity"], 1)

    def test_paragraph_metrics(self):
        result = self.analyzer.analyze(self.bursty_text)
        self.assertIn("paragraph_metrics", result)
        para = result["paragraph_metrics"]
        self.assertIn("paragraph_count", para)


if __name__ == "__main__":
    unittest.main()
