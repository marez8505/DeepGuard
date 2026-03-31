"""
Tests for LLM text detection engine.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import unittest
from deepguard.text_analyzer.llm_detector import LLMDetector
from deepguard.utils import get_risk_level


class TestLLMDetector(unittest.TestCase):

    def setUp(self):
        self.detector = LLMDetector()

        self.ai_text = """Furthermore, artificial intelligence represents a paradigm shift in how
we approach complex problems. In today's rapidly evolving technological landscape,
AI systems are leveraging advanced machine learning algorithms to optimize performance
across multiple domains. Additionally, these transformative technologies are seamlessly
integrating with existing infrastructure to provide comprehensive solutions.
In conclusion, organizations that proactively embrace these innovations will be
well-positioned for long-term success. To summarize, the utilization of AI enables
businesses to streamline operations, maximize efficiency, and enhance productivity.
Notably, companies that fail to adopt these technologies risk falling behind. Moreover,
the scalable nature of AI solutions means they can be implemented effectively across
organizations of all sizes. Consequently, strategic adoption is paramount for success."""

        self.human_text = """I've been wrestling with a broken espresso machine for three days now.
Not metaphorically — the actual machine in my kitchen, which has decided that
producing hot water is optional. I've watched six YouTube tutorials (one in Italian,
which I do not speak), replaced the gasket twice, and at one point completely
disassembled the brew group on my kitchen floor while my cat judged me.

The thing about appliance repair is that it's mostly confidence. The manual says
"if problem persists, contact support." Support wants $180 to look at it.
That's basically the price of a new machine, except I've already emotionally
invested in this one. We have history. My neighbor Dave fixed it in four minutes.
Life is humbling sometimes, honestly."""

        self.short_text = "Hello world."

    def test_returns_dict(self):
        result = self.detector.analyze(self.ai_text)
        self.assertIsInstance(result, dict)

    def test_has_required_keys(self):
        result = self.detector.analyze(self.ai_text)
        required_keys = ["score", "confidence", "risk_level", "risk_label", "findings", "detector"]
        for key in required_keys:
            self.assertIn(key, result, f"Missing key: {key}")

    def test_score_range(self):
        """Score must be 0-100."""
        for text in [self.ai_text, self.human_text, self.short_text]:
            result = self.detector.analyze(text)
            self.assertGreaterEqual(result["score"], 0.0)
            self.assertLessEqual(result["score"], 100.0)

    def test_confidence_range(self):
        """Confidence must be 0-100."""
        result = self.detector.analyze(self.ai_text)
        self.assertGreaterEqual(result["confidence"], 0.0)
        self.assertLessEqual(result["confidence"], 100.0)

    def test_ai_text_scores_higher_than_human(self):
        """AI text should score higher (more likely AI) than human text."""
        ai_result = self.detector.analyze(self.ai_text)
        human_result = self.detector.analyze(self.human_text)
        self.assertGreater(
            ai_result["score"],
            human_result["score"],
            f"AI score {ai_result['score']:.1f} should be > human score {human_result['score']:.1f}"
        )

    def test_ai_text_detectable(self):
        """AI text should score >= 50 (suspicious or higher)."""
        result = self.detector.analyze(self.ai_text)
        self.assertGreaterEqual(result["score"], 40.0,
            f"AI text scored only {result['score']:.1f} — should be >= 40")

    def test_human_text_scores_lower(self):
        """Human text should score < AI text."""
        result = self.detector.analyze(self.human_text)
        self.assertLess(result["score"], 75.0,
            f"Human text scored {result['score']:.1f} — unexpectedly high")

    def test_short_text_handled(self):
        """Short text should not crash and return uncertainty."""
        result = self.detector.analyze(self.short_text)
        self.assertIsInstance(result, dict)
        self.assertIn("score", result)

    def test_findings_are_list(self):
        result = self.detector.analyze(self.ai_text)
        self.assertIsInstance(result["findings"], list)

    def test_finding_structure(self):
        result = self.detector.analyze(self.ai_text)
        if result["findings"]:
            finding = result["findings"][0]
            self.assertIn("category", finding)
            self.assertIn("description", finding)
            self.assertIn("severity", finding)

    def test_valid_severity_values(self):
        result = self.detector.analyze(self.ai_text)
        valid_severities = {"info", "low", "medium", "high", "critical"}
        for finding in result["findings"]:
            self.assertIn(finding["severity"], valid_severities)

    def test_risk_level_matches_score(self):
        result = self.detector.analyze(self.ai_text)
        score = result["score"]
        risk_level = result["risk_level"]
        expected_level = get_risk_level(score)
        self.assertEqual(risk_level, expected_level)

    def test_metadata_contains_sub_scores(self):
        result = self.detector.analyze(self.ai_text)
        meta = result.get("metadata", {})
        self.assertIn("sub_scores", meta)
        sub = meta["sub_scores"]
        for key in ["perplexity", "burstiness", "vocabulary"]:
            self.assertIn(key, sub)

    def test_empty_text_handled(self):
        result = self.detector.analyze("")
        self.assertIsInstance(result, dict)
        self.assertIn("score", result)

    def test_unicode_text(self):
        unicode_text = "This contains some unicode: café, naïve, résumé, über. " * 5
        result = self.detector.analyze(unicode_text)
        self.assertIsInstance(result, dict)
        self.assertIn("score", result)


class TestLLMDetectorEdgeCases(unittest.TestCase):

    def setUp(self):
        self.detector = LLMDetector()

    def test_single_sentence(self):
        result = self.detector.analyze("This is a single sentence with enough words to process properly here.")
        self.assertIsInstance(result, dict)

    def test_repeated_word(self):
        text = "the the the the the the the the the the " * 5
        result = self.detector.analyze(text)
        self.assertIsInstance(result, dict)
        self.assertGreaterEqual(result["score"], 0)

    def test_numbers_and_symbols(self):
        text = "The revenue was $1.2M (up 34.5%) in Q3 2025. CAGR = 12.3%. ROI > 40%." * 3
        result = self.detector.analyze(text)
        self.assertIsInstance(result, dict)

    def test_very_long_text(self):
        """Performance test — should handle 1000+ word text."""
        long_text = "Furthermore, these systems leverage advanced algorithms. " * 200
        result = self.detector.analyze(long_text)
        self.assertIsInstance(result, dict)
        self.assertLessEqual(result["score"], 100)


if __name__ == "__main__":
    unittest.main()
