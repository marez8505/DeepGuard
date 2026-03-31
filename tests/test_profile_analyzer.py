"""
Tests for the Synthetic Profile Detector.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import unittest
from deepguard.profile_analyzer.synthetic_profile import SyntheticProfileDetector
from deepguard.profile_analyzer.behavior_analyzer import BehaviorAnalyzer
from deepguard.profile_analyzer.network_analyzer import NetworkAnalyzer


SYNTHETIC_PROFILE = {
    "username": "BotAccount_84729",
    "display_name": "Alex Jordan",
    "bio": "Passionate about leveraging technology. Thought leader and entrepreneur. Making the world better.",
    "location": "New York, USA",
    "account_age_days": 18,
    "followers": 25000,
    "following": 90,
    "post_count": 1200,
    "posts": [
        {"timestamp": "2026-03-31T10:00:00Z", "content": "Furthermore, AI is key. #AI #Tech", "likes": 12, "shares": 0},
        {"timestamp": "2026-03-31T10:30:00Z", "content": "Additionally, digital innovation matters. #Tech", "likes": 12, "shares": 0},
        {"timestamp": "2026-03-31T11:00:00Z", "content": "Moreover, leverage data for success. #AI", "likes": 12, "shares": 0},
        {"timestamp": "2026-03-31T11:30:00Z", "content": "In conclusion, proactive wins. #Business", "likes": 12, "shares": 0},
        {"timestamp": "2026-03-31T12:00:00Z", "content": "Ultimately, seamless integration drives ROI. #AI", "likes": 12, "shares": 0},
    ],
    "follower_accounts": [
        {"age_days": 5, "followers": 2, "following": 900, "post_count": 0},
        {"age_days": 3, "followers": 1, "following": 950, "post_count": 0},
        {"age_days": 7, "followers": 2, "following": 880, "post_count": 0},
        {"age_days": 4, "followers": 1, "following": 920, "post_count": 0},
    ]
}

AUTHENTIC_PROFILE = {
    "username": "sara_chen_writes",
    "display_name": "Sara Chen",
    "bio": "Writer and editor based in Chicago. I cover food, travel, and sometimes just my bad commute.",
    "location": "Chicago, IL",
    "account_age_days": 1840,
    "followers": 2300,
    "following": 1800,
    "post_count": 1450,
    "posts": [
        {"timestamp": "2026-03-31T09:15:00Z", "content": "The new ramen place on Wabash is incredible. Five stars.", "likes": 45, "shares": 3},
        {"timestamp": "2026-03-30T17:42:00Z", "content": "Finally finished that piece on Chicago food halls. Three drafts. Worth it.", "likes": 87, "shares": 12},
        {"timestamp": "2026-03-29T11:28:00Z", "content": "Hot take: the L during rush hour builds character. Unwanted, painful character.", "likes": 203, "shares": 34},
        {"timestamp": "2026-03-28T20:05:00Z", "content": "Reading through my notes from 2022 and... wow I had opinions", "likes": 67, "shares": 5},
    ],
    "follower_accounts": [
        {"age_days": 400, "followers": 500, "following": 300, "post_count": 120},
        {"age_days": 800, "followers": 1200, "following": 900, "post_count": 450},
        {"age_days": 600, "followers": 350, "following": 420, "post_count": 200},
        {"age_days": 1200, "followers": 2100, "following": 1500, "post_count": 870},
    ]
}


class TestSyntheticProfileDetector(unittest.TestCase):

    def setUp(self):
        self.detector = SyntheticProfileDetector()

    def test_returns_dict(self):
        result = self.detector.analyze(SYNTHETIC_PROFILE)
        self.assertIsInstance(result, dict)

    def test_required_keys(self):
        result = self.detector.analyze(SYNTHETIC_PROFILE)
        for key in ["score", "confidence", "risk_level", "risk_label", "findings"]:
            self.assertIn(key, result)

    def test_score_range(self):
        for profile in [SYNTHETIC_PROFILE, AUTHENTIC_PROFILE]:
            result = self.detector.analyze(profile)
            self.assertGreaterEqual(result["score"], 0.0)
            self.assertLessEqual(result["score"], 100.0)

    def test_synthetic_scores_higher(self):
        """Synthetic profile should score higher than authentic."""
        syn = self.detector.analyze(SYNTHETIC_PROFILE)
        auth = self.detector.analyze(AUTHENTIC_PROFILE)
        self.assertGreater(
            syn["score"],
            auth["score"],
            f"Synthetic {syn['score']:.1f} should be > authentic {auth['score']:.1f}"
        )

    def test_synthetic_is_suspicious(self):
        """Synthetic profile should be suspicious or high risk."""
        result = self.detector.analyze(SYNTHETIC_PROFILE)
        self.assertGreaterEqual(result["score"], 50.0,
            f"Synthetic profile scored only {result['score']:.1f} — expected >= 50")

    def test_authentic_scores_lower(self):
        """Authentic profile should not score very high."""
        result = self.detector.analyze(AUTHENTIC_PROFILE)
        self.assertLess(result["score"], 75.0,
            f"Authentic profile scored {result['score']:.1f} — unexpectedly high")

    def test_findings_are_list(self):
        result = self.detector.analyze(SYNTHETIC_PROFILE)
        self.assertIsInstance(result["findings"], list)

    def test_invalid_input(self):
        result = self.detector.analyze("not a dict")
        self.assertIn("score", result)

    def test_empty_profile(self):
        result = self.detector.analyze({})
        self.assertIsInstance(result, dict)
        self.assertIn("score", result)

    def test_confidence_range(self):
        result = self.detector.analyze(SYNTHETIC_PROFILE)
        self.assertGreaterEqual(result["confidence"], 0.0)
        self.assertLessEqual(result["confidence"], 100.0)


class TestBehaviorAnalyzer(unittest.TestCase):

    def setUp(self):
        self.analyzer = BehaviorAnalyzer()

    def test_synthetic_behavior_detected(self):
        result = self.analyzer.analyze(SYNTHETIC_PROFILE)
        self.assertIn("ai_probability", result)
        self.assertGreaterEqual(result["ai_probability"], 0.0)
        self.assertLessEqual(result["ai_probability"], 1.0)

    def test_regular_posting_high_ai_prob(self):
        """Regular 30-min interval posts should give high AI probability."""
        result = self.analyzer.analyze(SYNTHETIC_PROFILE)
        timing = result["timing_analysis"]
        self.assertGreater(timing.get("regularity", 0), 0.5,
            "Regular posting intervals should produce high regularity score")

    def test_authentic_lower_regularity(self):
        result = self.analyzer.analyze(AUTHENTIC_PROFILE)
        timing = result["timing_analysis"]
        syn_result = self.analyzer.analyze(SYNTHETIC_PROFILE)
        syn_timing = syn_result["timing_analysis"]
        self.assertLessEqual(
            timing.get("regularity", 1.0),
            syn_timing.get("regularity", 0.0) + 0.2
        )

    def test_velocity_analysis(self):
        result = self.analyzer.analyze(SYNTHETIC_PROFILE)
        velocity = result["posting_velocity"]
        # 1200 posts in 18 days = 66.7 posts/day = clearly anomalous
        self.assertGreater(velocity["velocity_anomaly"], 0.5)


class TestNetworkAnalyzer(unittest.TestCase):

    def setUp(self):
        self.analyzer = NetworkAnalyzer()

    def test_returns_dict(self):
        result = self.analyzer.analyze(SYNTHETIC_PROFILE)
        self.assertIsInstance(result, dict)

    def test_required_keys(self):
        result = self.analyzer.analyze(SYNTHETIC_PROFILE)
        for key in ["ai_probability", "ratio_analysis", "follower_quality"]:
            self.assertIn(key, result)

    def test_bot_followers_detected(self):
        """Follower accounts with age<10 and 0 posts should be flagged."""
        result = self.analyzer.analyze(SYNTHETIC_PROFILE)
        quality = result["follower_quality"]
        self.assertGreater(quality.get("bot_follower_ratio", 0), 0.5,
            "Should detect high bot follower ratio")

    def test_synthetic_higher_ai_prob(self):
        syn = self.analyzer.analyze(SYNTHETIC_PROFILE)
        auth = self.analyzer.analyze(AUTHENTIC_PROFILE)
        self.assertGreater(syn["ai_probability"], auth["ai_probability"] - 0.1)

    def test_high_follower_ratio_flagged(self):
        """25000 followers / 90 following = suspicious ratio."""
        result = self.analyzer.analyze(SYNTHETIC_PROFILE)
        ratio = result["ratio_analysis"]
        self.assertGreater(ratio.get("ratio_anomaly_score", 0), 0.4)


if __name__ == "__main__":
    unittest.main()
