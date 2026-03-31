"""
Synthetic Profile Detector
==========================
Core engine for detecting synthetic/fake social media profiles.

Aggregates signals from:
- Bio text analysis (via LLM detector)
- Profile photo analysis (via image detector)
- Behavioral analysis (posting patterns)
- Network analysis (follower/following patterns)
- Temporal analysis (account age vs activity)

Synthetic profiles powered by AI are used in:
- Corporate espionage and targeted spear phishing
- Influence operations and disinformation campaigns
- Romance scams with AI-generated personas
- Market manipulation (fake reviews, fake stock tips)

Author: Edward Marez
License: MIT
"""

import os
from typing import Dict, List, Optional
from deepguard.utils import (
    clamp, make_analysis_result, make_finding, Timer
)
from deepguard.profile_analyzer.behavior_analyzer import BehaviorAnalyzer
from deepguard.profile_analyzer.network_analyzer import NetworkAnalyzer
from deepguard.text_analyzer.llm_detector import LLMDetector


class SyntheticProfileDetector:
    """
    Main synthetic social media profile detection engine.

    Analysis components:
    1. Bio/About Analysis (20%): LLM-generated bio detection
    2. Behavioral Analysis (35%): Posting patterns and timing
    3. Network Analysis (30%): Follower/following metrics
    4. Temporal Analysis (15%): Account age vs activity consistency

    Expected JSON profile format:
    {
        "username": "string",
        "display_name": "string",
        "bio": "string",
        "location": "string",
        "website": "string",
        "account_age_days": int,
        "followers": int,
        "following": int,
        "post_count": int,
        "verified": bool,
        "profile_photo_path": "optional/path/to/photo.jpg",
        "posts": [
            {
                "timestamp": "ISO8601",
                "content": "string",
                "likes": int,
                "shares": int,
                "comments": int
            }
        ],
        "follower_accounts": [
            {"age_days": int, "followers": int, "following": int, "post_count": int}
        ]
    }
    """

    def __init__(self):
        self._behavior = BehaviorAnalyzer()
        self._network = NetworkAnalyzer()
        self._text = LLMDetector()

    def analyze(self, profile_data: Dict) -> Dict:
        """
        Full synthetic profile analysis.

        Args:
            profile_data: Profile JSON dict

        Returns:
            Standardized analysis result dict
        """
        timer = Timer()

        # Validate input
        if not isinstance(profile_data, dict):
            return make_analysis_result(
                detector="SyntheticProfileDetector",
                score=50.0,
                confidence=0.0,
                findings=[make_finding("invalid_input", "Profile data must be a dictionary", "info")],
                metadata={"error": "invalid_input"}
            )

        # Run sub-analyzers
        bio_result = self._analyze_bio(profile_data)
        behavior_result = self._behavior.analyze(profile_data)
        network_result = self._network.analyze(profile_data)
        temporal_result = self._analyze_temporal(profile_data)
        photo_result = self._analyze_profile_photo(profile_data)
        identity_result = self._analyze_identity_consistency(profile_data)

        # Weights
        bio_ai = bio_result.get("ai_probability", 0.5)
        behavior_ai = behavior_result.get("ai_probability", 0.5)
        network_ai = network_result.get("ai_probability", 0.5)
        temporal_ai = temporal_result.get("ai_probability", 0.5)
        photo_ai = photo_result.get("ai_probability", 0.5)

        # Photo analysis gets added weight when available
        if photo_result.get("analyzed", False):
            weights = [0.15, 0.30, 0.25, 0.10, 0.20]
            probs = [bio_ai, behavior_ai, network_ai, temporal_ai, photo_ai]
        else:
            weights = [0.20, 0.35, 0.30, 0.15, 0.0]
            probs = [bio_ai, behavior_ai, network_ai, temporal_ai, 0.0]

        composite = sum(p * w for p, w in zip(probs, weights)) / max(sum(weights), 0.001)
        score = composite * 100

        confidence = self._estimate_confidence(
            profile_data, bio_result, behavior_result, network_result
        )
        findings = self._generate_findings(
            profile_data, bio_result, behavior_result,
            network_result, temporal_result, photo_result,
            identity_result, score
        )

        return make_analysis_result(
            detector="SyntheticProfileDetector",
            score=score,
            confidence=confidence,
            findings=findings,
            metadata={
                "username": profile_data.get("username", "unknown"),
                "sub_scores": {
                    "bio_text": round(bio_ai * 100, 2),
                    "behavioral": round(behavior_ai * 100, 2),
                    "network": round(network_ai * 100, 2),
                    "temporal": round(temporal_ai * 100, 2),
                    "profile_photo": round(photo_ai * 100, 2)
                },
                "bio_analysis": bio_result,
                "behavior_analysis": behavior_result,
                "network_analysis": network_result,
                "temporal_analysis": temporal_result,
                "identity_analysis": identity_result,
                "analysis_time_ms": round(timer.elapsed_ms(), 2)
            }
        )

    # ─────────────────────────────────────────────────────────────────────────

    def _analyze_bio(self, profile_data: Dict) -> Dict:
        """Analyze bio/about text for AI generation."""
        bio = profile_data.get("bio", "")
        name = profile_data.get("display_name", "")
        location = profile_data.get("location", "")

        combined_text = " ".join(filter(None, [bio, name, location]))

        if len(combined_text.split()) < 5:
            return {"ai_probability": 0.4, "word_count": len(combined_text.split()),
                    "error": "bio_too_short"}

        result = self._text.analyze(combined_text)
        return {
            "ai_probability": result["score"] / 100,
            "llm_score": result["score"],
            "confidence": result["confidence"],
            "word_count": len(combined_text.split()),
            "findings": result.get("findings", [])
        }

    def _analyze_temporal(self, profile_data: Dict) -> Dict:
        """
        Analyze account age vs activity level consistency.
        New accounts with huge post counts = synthetic.
        Very old accounts with almost no posts = potentially dormant bot.
        """
        account_age_days = profile_data.get("account_age_days", 365)
        post_count = profile_data.get("post_count", 0)
        followers = profile_data.get("followers", 0)

        if account_age_days <= 0:
            account_age_days = 1

        posts_per_day = post_count / account_age_days
        followers_per_day = followers / account_age_days

        # Anomaly detection
        signals = []

        # Very new account with lots of content
        if account_age_days < 30 and post_count > 200:
            signals.append(0.85)
        elif account_age_days < 90 and post_count > 1000:
            signals.append(0.80)
        else:
            signals.append(0.20)

        # Very high follower acquisition rate
        if followers_per_day > 500:
            signals.append(0.85)
        elif followers_per_day > 100:
            signals.append(0.55)
        else:
            signals.append(0.20)

        # Account with 0 posts but many followers = purchased followers
        if post_count == 0 and followers > 1000:
            signals.append(0.80)
        elif post_count < 5 and followers > 10000:
            signals.append(0.90)
        else:
            signals.append(0.20)

        ai_prob = sum(signals) / len(signals) if signals else 0.5

        return {
            "ai_probability": round(clamp(ai_prob), 4),
            "posts_per_day": round(posts_per_day, 3),
            "followers_per_day": round(followers_per_day, 2),
            "account_age_days": account_age_days
        }

    def _analyze_profile_photo(self, profile_data: Dict) -> Dict:
        """Analyze profile photo if path provided."""
        photo_path = profile_data.get("profile_photo_path", "")
        if not photo_path or not os.path.exists(str(photo_path)):
            return {"ai_probability": 0.5, "analyzed": False}

        try:
            from deepguard.image_analyzer.deepfake_image import DeepfakeImageDetector
            detector = DeepfakeImageDetector()
            result = detector.analyze_file(photo_path)
            return {
                "ai_probability": result["score"] / 100,
                "image_score": result["score"],
                "confidence": result["confidence"],
                "analyzed": True
            }
        except Exception as e:
            return {"ai_probability": 0.5, "analyzed": False, "error": str(e)}

    def _analyze_identity_consistency(self, profile_data: Dict) -> Dict:
        """
        Check for internal consistency in profile identity claims.
        AI-generated profiles sometimes have internally inconsistent details.
        """
        username = profile_data.get("username", "")
        display_name = profile_data.get("display_name", "")
        bio = profile_data.get("bio", "")
        location = profile_data.get("location", "")
        website = profile_data.get("website", "")

        inconsistencies = []

        # Username vs display name mismatch (e.g., username="JohnSmith42847638" with no name in bio)
        if username and display_name:
            username_lower = username.lower().replace("_", "").replace(".", "")
            name_parts = display_name.lower().split()
            name_in_username = any(part in username_lower for part in name_parts if len(part) > 2)
            if not name_in_username and len(username) > 15 and username[-4:].isdigit():
                inconsistencies.append("Username has random number suffix — pattern of auto-generated accounts")

        # Bio mentions location inconsistently
        if location and bio:
            location_words = set(location.lower().split())
            bio_lower = bio.lower()
            location_in_bio = any(word in bio_lower for word in location_words if len(word) > 3)
            # Not necessarily suspicious, just a note

        # Check for generic bio phrases
        generic_bio_phrases = [
            "passionate about", "love to share", "follow for follow",
            "official account", "all things", "lover of life",
            "entrepreneur", "visionary", "thought leader",
            "digital nomad", "making the world a better place"
        ]
        bio_lower = bio.lower()
        generic_count = sum(1 for phrase in generic_bio_phrases if phrase in bio_lower)
        if generic_count >= 2:
            inconsistencies.append(f"Bio contains {generic_count} generic phrases typical of AI-generated profiles")

        return {
            "inconsistencies": inconsistencies,
            "inconsistency_count": len(inconsistencies),
            "generic_bio_phrases": generic_count
        }

    # ─────────────────────────────────────────────────────────────────────────

    def _estimate_confidence(
        self,
        profile_data: Dict,
        bio: Dict,
        behavior: Dict,
        network: Dict
    ) -> float:
        """Estimate confidence based on data completeness."""
        base = 40.0
        if profile_data.get("posts"):
            base += 15
        if len(profile_data.get("posts", [])) > 20:
            base += 10
        if profile_data.get("follower_accounts"):
            base += 15
        if profile_data.get("bio") and len(profile_data["bio"].split()) > 10:
            base += 10
        if profile_data.get("profile_photo_path"):
            base += 10
        return round(clamp(base, 20.0, 90.0), 2)

    def _generate_findings(
        self,
        profile_data: Dict,
        bio: Dict,
        behavior: Dict,
        network: Dict,
        temporal: Dict,
        photo: Dict,
        identity: Dict,
        score: float
    ) -> List[Dict]:
        """Generate human-readable findings."""
        findings = []

        # Bio findings
        bio_ai = bio.get("ai_probability", 0.5)
        if bio_ai > 0.65:
            findings.append(make_finding(
                "ai_generated_bio",
                f"Profile bio appears AI-generated (score: {bio_ai*100:.1f}/100)",
                "high" if bio_ai > 0.80 else "medium",
                evidence=f"LLM detection score: {bio.get('llm_score', 0):.1f}/100",
                score_contribution=round(bio_ai * 20, 2)
            ))

        # Behavioral findings
        timing = behavior.get("timing_analysis", {})
        regularity = timing.get("regularity", 0)
        if regularity > 0.75:
            findings.append(make_finding(
                "automated_posting_pattern",
                f"Posting intervals are unnaturally regular (regularity: {regularity:.3f})",
                "high",
                evidence=f"Interval CoV: {timing.get('interval_cov', 0):.3f} (bots: <0.2, humans: >0.5)",
                score_contribution=20.0
            ))

        velocity = behavior.get("posting_velocity", {})
        if velocity.get("posts_per_day", 0) > 20:
            findings.append(make_finding(
                "excessive_posting_rate",
                f"Posting rate is extremely high: {velocity['posts_per_day']:.1f} posts/day",
                "high",
                evidence="Normal users post 1-10 times/day",
                score_contribution=15.0
            ))

        # Network findings
        ratio = network.get("ratio_analysis", {})
        if ratio.get("ratio_anomaly_score", 0) > 0.65:
            findings.append(make_finding(
                "abnormal_follower_ratio",
                f"Follower/following ratio is abnormal (pattern: {ratio.get('pattern', 'unknown')})",
                "medium",
                evidence=f"Ratio: {ratio.get('follower_following_ratio', 0):.1f}",
                score_contribution=10.0
            ))

        fq = network.get("follower_quality", {})
        bot_ratio = fq.get("bot_follower_ratio", 0)
        if bot_ratio > 0.30:
            findings.append(make_finding(
                "low_quality_followers",
                f"{bot_ratio:.0%} of sampled followers show bot characteristics",
                "high",
                evidence="Followers have very new accounts with few or no posts",
                score_contribution=20.0
            ))

        # Temporal findings
        temporal_ai = temporal.get("ai_probability", 0.5)
        if temporal_ai > 0.7:
            findings.append(make_finding(
                "temporal_inconsistency",
                "Account age vs activity level is inconsistent with organic growth",
                "high" if temporal_ai > 0.8 else "medium",
                evidence=(
                    f"Posts/day: {temporal.get('posts_per_day', 0):.1f}, "
                    f"Followers/day: {temporal.get('followers_per_day', 0):.1f}"
                ),
                score_contribution=15.0
            ))

        # Photo finding
        if photo.get("analyzed") and photo.get("ai_probability", 0) > 0.65:
            findings.append(make_finding(
                "ai_generated_profile_photo",
                f"Profile photo shows AI generation indicators (score: {photo.get('image_score', 0):.1f}/100)",
                "high",
                score_contribution=25.0
            ))

        # Identity findings
        for inconsistency in identity.get("inconsistencies", []):
            findings.append(make_finding(
                "identity_inconsistency",
                inconsistency,
                "medium",
                score_contribution=5.0
            ))

        return findings
