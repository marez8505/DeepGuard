"""
Tests for the AI Phishing Detector.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import unittest
from deepguard.text_analyzer.phishing_detector import PhishingDetector


class TestPhishingDetector(unittest.TestCase):

    def setUp(self):
        self.detector = PhishingDetector()

        self.phishing_email = """Dear Valued Customer,
We want to inform you that we have detected unusual activity on your PayPal account.
Please be advised that failure to verify your account immediately will result in
account suspension. To ensure the security of your account, click here:
https://paypal-verify.bit.ly/secure
Thank you for your continued trust. We value your relationship with us.
With warm regards, PayPal Security Team"""

        self.legitimate_email = """Hi Sarah,
Quick update on the project timeline: we're on track for the Friday deadline.
I reviewed the draft you sent yesterday and left some comments in the doc.
Main thing is section 3 needs more detail — can you add some examples?
The client meeting is still Thursday at 2pm. Let me know if you need anything.
Best, Marcus"""

        self.urgency_text = """URGENT: Your account expires in 24 hours!
Unusual activity detected on your account.
Immediate action required to avoid suspension.
Verify your credit card information NOW."""

    def test_returns_dict(self):
        result = self.detector.analyze(self.phishing_email)
        self.assertIsInstance(result, dict)

    def test_required_keys(self):
        result = self.detector.analyze(self.phishing_email)
        for key in ["phishing_score", "ai_crafted_probability", "is_phishing",
                    "is_ai_crafted", "findings", "pattern_matches"]:
            self.assertIn(key, result)

    def test_phishing_score_range(self):
        for text in [self.phishing_email, self.legitimate_email]:
            result = self.detector.analyze(text)
            self.assertGreaterEqual(result["phishing_score"], 0.0)
            self.assertLessEqual(result["phishing_score"], 100.0)

    def test_ai_crafted_probability_range(self):
        result = self.detector.analyze(self.phishing_email)
        self.assertGreaterEqual(result["ai_crafted_probability"], 0.0)
        self.assertLessEqual(result["ai_crafted_probability"], 1.0)

    def test_phishing_email_detected(self):
        """Phishing email should be detected as phishing."""
        result = self.detector.analyze(self.phishing_email)
        self.assertTrue(result["is_phishing"],
            f"Phishing email not detected. Score: {result['phishing_score']:.1f}")

    def test_legitimate_email_not_phishing(self):
        """Legitimate email should not be flagged as phishing."""
        result = self.detector.analyze(self.legitimate_email)
        self.assertFalse(result["is_phishing"],
            f"Legitimate email flagged as phishing. Score: {result['phishing_score']:.1f}")

    def test_phishing_higher_score_than_legit(self):
        """Phishing email should score higher than legitimate."""
        phish = self.detector.analyze(self.phishing_email)
        legit = self.detector.analyze(self.legitimate_email)
        self.assertGreater(phish["phishing_score"], legit["phishing_score"])

    def test_brand_impersonation_detected(self):
        """PayPal impersonation should be detected."""
        result = self.detector.analyze(self.phishing_email)
        matches = result["pattern_matches"]
        brands = matches.get("brand_impersonation", {}).get("brands_found", [])
        self.assertIn("paypal", brands)

    def test_urgency_detected(self):
        """Urgency patterns should be detected."""
        result = self.detector.analyze(self.urgency_text)
        matches = result["pattern_matches"]
        urgency = matches.get("urgency", {})
        self.assertGreater(urgency.get("count", 0), 0)

    def test_suspicious_url_detected(self):
        """Suspicious URL (bit.ly) should be detected."""
        result = self.detector.analyze(self.phishing_email)
        url_matches = result["pattern_matches"].get("urls", {})
        self.assertGreater(url_matches.get("count", 0), 0)

    def test_findings_are_list(self):
        result = self.detector.analyze(self.phishing_email)
        self.assertIsInstance(result["findings"], list)

    def test_findings_have_structure(self):
        result = self.detector.analyze(self.phishing_email)
        if result["findings"]:
            f = result["findings"][0]
            self.assertIn("category", f)
            self.assertIn("description", f)
            self.assertIn("severity", f)

    def test_score_for_detection(self):
        """score_for_detection should return 0-100."""
        score = self.detector.score_for_detection(self.phishing_email)
        self.assertGreaterEqual(score, 0.0)
        self.assertLessEqual(score, 100.0)

    def test_formality_urgency_mismatch(self):
        """AI phishing has formal language + urgent request = mismatch."""
        result = self.detector.analyze(self.phishing_email)
        mismatch = result["pattern_matches"].get("formality_urgency_mismatch", {})
        # The phishing email has both formal phrases and urgency
        self.assertIn("is_mismatch", mismatch)

    def test_empty_text_no_crash(self):
        result = self.detector.analyze("")
        self.assertIsInstance(result, dict)
        self.assertIn("phishing_score", result)

    def test_is_phishing_bool(self):
        result = self.detector.analyze(self.phishing_email)
        self.assertIsInstance(result["is_phishing"], bool)
        self.assertIsInstance(result["is_ai_crafted"], bool)


class TestPhishingDetectorPatterns(unittest.TestCase):

    def setUp(self):
        self.detector = PhishingDetector()

    def test_credential_harvesting_phrases(self):
        text = "Please enter your password and confirm your account details to continue."
        result = self.detector.analyze(text)
        cred = result["pattern_matches"].get("credential_harvesting", {})
        self.assertGreater(cred.get("count", 0), 0)

    def test_ai_transition_phrases(self):
        text = """Furthermore, we want to inform you that your account is at risk.
        Additionally, please be advised that you must verify immediately.
        Moreover, your cooperation is greatly appreciated."""
        result = self.detector.analyze(text)
        markers = result["pattern_matches"].get("ai_markers", {})
        self.assertGreater(markers.get("ai_transitions", 0), 0)

    def test_over_polite_phrases(self):
        text = "Thank you for your continued trust. We value your relationship with us. As a valued customer."
        result = self.detector.analyze(text)
        markers = result["pattern_matches"].get("ai_markers", {})
        self.assertGreater(markers.get("over_polite", 0), 0)


if __name__ == "__main__":
    unittest.main()
