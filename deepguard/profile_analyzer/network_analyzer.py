"""
Network Analyzer
================
Analyzes social media network graph heuristics for synthetic profile detection.

Synthetic account network signatures:
- Abnormal follower/following ratios
- High proportion of followers with similar characteristics (bot networks)
- Geographic impossibilities (followers all from same city, account claims elsewhere)
- Network creation date clustering (coordinated account creation)
- Following patterns targeting specific political/commercial accounts

Author: Edward Marez
License: MIT
"""

import math
from typing import Dict, List, Optional
from deepguard.utils import mean, std_dev, clamp, coefficient_of_variation


class NetworkAnalyzer:
    """
    Analyzes network patterns for synthetic profile detection.

    Works with profile JSON data containing follower/following statistics.
    """

    def analyze(self, profile_data: Dict) -> Dict:
        """
        Analyze network patterns.

        Expected profile_data:
        {
            "followers": N,
            "following": N,
            "account_age_days": N,
            "follower_accounts": [
                {"age_days": N, "followers": N, "following": N, "post_count": N},
                ...
            ],
            "following_accounts": [...],
            "location": "str",
            "mutual_ratio": float  # Optional
        }
        """
        followers = profile_data.get("followers", 0)
        following = profile_data.get("following", 0)
        account_age_days = profile_data.get("account_age_days", 365)
        follower_accounts = profile_data.get("follower_accounts", [])
        mutual_ratio = profile_data.get("mutual_ratio", None)

        ratio_result = self._analyze_ratio(followers, following, account_age_days)
        follower_quality = self._analyze_follower_quality(follower_accounts)
        growth_result = self._analyze_growth_pattern(
            followers, account_age_days, profile_data
        )
        network_clustering = self._analyze_network_clustering(follower_accounts)

        ai_prob = self._compute_ai_probability(
            ratio_result, follower_quality, growth_result, network_clustering,
            followers, following, account_age_days, mutual_ratio
        )

        return {
            "ai_probability": round(ai_prob, 4),
            "ratio_analysis": ratio_result,
            "follower_quality": follower_quality,
            "growth_analysis": growth_result,
            "network_clustering": network_clustering
        }

    # ─────────────────────────────────────────────────────────────────────────

    def _analyze_ratio(
        self, followers: int, following: int, account_age_days: int
    ) -> Dict:
        """Analyze follower/following ratio and its implications."""
        if following == 0:
            ff_ratio = float('inf') if followers > 0 else 1.0
        else:
            ff_ratio = followers / following

        # Suspicious ratio thresholds
        if ff_ratio > 100:
            ratio_anomaly = 0.80  # Celebrity-level ratio on unknown account
            pattern = "inflated_followers"
        elif ff_ratio > 20:
            ratio_anomaly = 0.65
            pattern = "high_follower_ratio"
        elif ff_ratio < 0.05 and following > 5000:
            ratio_anomaly = 0.70  # Mass following with few followers = aggressive bot
            pattern = "aggressive_follower"
        elif 0.5 <= ff_ratio <= 2.0:
            ratio_anomaly = 0.15  # Natural reciprocal following
            pattern = "natural"
        else:
            ratio_anomaly = 0.35
            pattern = "moderate_anomaly"

        # Account-age adjusted followers
        followers_per_day = followers / max(1, account_age_days)
        if followers_per_day > 1000:
            growth_anomaly = 0.85  # Viral unlikely; probably purchased
        elif followers_per_day > 100:
            growth_anomaly = 0.60
        elif followers_per_day > 20:
            growth_anomaly = 0.35
        else:
            growth_anomaly = 0.15

        return {
            "follower_following_ratio": round(ff_ratio, 2) if ff_ratio != float('inf') else 9999,
            "ratio_anomaly_score": round(ratio_anomaly, 4),
            "pattern": pattern,
            "followers_per_day": round(followers_per_day, 2),
            "growth_anomaly": round(growth_anomaly, 4)
        }

    def _analyze_follower_quality(self, follower_accounts: List[Dict]) -> Dict:
        """
        Analyze characteristics of follower accounts.
        Bot-network accounts have clusters of similarly-aged, low-activity accounts.
        """
        if not follower_accounts:
            return {"quality_score": 0.5, "bot_follower_ratio": 0.0}

        # Analyze follower account characteristics
        ages = [a.get("age_days", 365) for a in follower_accounts]
        post_counts = [a.get("post_count", 10) for a in follower_accounts]
        follower_follower_counts = [a.get("followers", 100) for a in follower_accounts]

        # Very new accounts with no posts = bot accounts
        bot_indicators = sum(
            1 for a in follower_accounts
            if a.get("age_days", 365) < 30 and a.get("post_count", 10) < 5
        )
        bot_follower_ratio = bot_indicators / len(follower_accounts)

        # Clustering: are followers all similar age? (coordinated account creation)
        age_cov = coefficient_of_variation(ages) if ages else 1.0
        age_uniformity = 1.0 / (1.0 + age_cov)

        # Post count anomaly: followers with many posts = more authentic
        mean_posts = mean(post_counts)
        post_quality = min(1.0, mean_posts / 100)  # Higher posts = more real

        # Quality score: high = followers are likely real
        quality_score = (1.0 - bot_follower_ratio) * 0.5 + post_quality * 0.3 + (1.0 - age_uniformity) * 0.2

        return {
            "quality_score": round(quality_score, 4),
            "bot_follower_ratio": round(bot_follower_ratio, 4),
            "mean_follower_age_days": round(mean(ages), 1) if ages else 0,
            "age_uniformity": round(age_uniformity, 4),
            "mean_follower_posts": round(mean_posts, 1),
            "followers_analyzed": len(follower_accounts)
        }

    def _analyze_growth_pattern(
        self, followers: int, account_age_days: int, profile_data: Dict
    ) -> Dict:
        """
        Analyze follower growth pattern. Natural growth is gradual;
        purchased/bot followers arrive in sudden bursts.
        """
        # Use historical data if available
        growth_history = profile_data.get("follower_growth_history", [])

        if len(growth_history) < 3:
            # Estimate from current stats
            if account_age_days < 30 and followers > 10000:
                pattern = "suspicious_early_growth"
                anomaly = 0.85
            elif account_age_days < 90 and followers > 50000:
                pattern = "suspicious_rapid_growth"
                anomaly = 0.75
            else:
                pattern = "unknown"
                anomaly = 0.40
            return {"pattern": pattern, "growth_anomaly": anomaly}

        # Analyze growth rate variance
        growth_rates = []
        for i in range(1, len(growth_history)):
            prev = growth_history[i-1].get("followers", 0)
            curr = growth_history[i].get("followers", 0)
            growth_rates.append(curr - prev)

        growth_cov = coefficient_of_variation(growth_rates) if growth_rates else 1.0
        max_growth = max(growth_rates) if growth_rates else 0
        mean_growth = mean(growth_rates) if growth_rates else 0

        # Sudden spike = purchased followers
        if mean_growth > 0 and max_growth > mean_growth * 10:
            anomaly = 0.80
            pattern = "sudden_growth_spike"
        elif growth_cov < 0.15:
            anomaly = 0.65  # Too regular growth = manipulated
            pattern = "suspiciously_regular_growth"
        else:
            anomaly = 0.20
            pattern = "organic_growth"

        return {
            "pattern": pattern,
            "growth_anomaly": round(anomaly, 4),
            "growth_cov": round(growth_cov, 4),
            "max_growth": round(max_growth, 0),
            "mean_growth": round(mean_growth, 2)
        }

    def _analyze_network_clustering(self, follower_accounts: List[Dict]) -> Dict:
        """
        Analyze for clustered network patterns (coordinated inauthentic behavior).
        """
        if len(follower_accounts) < 10:
            return {"clustering_score": 0.5, "coordination_indicators": []}

        indicators = []

        # Check if followers are all from same time period
        ages = [a.get("age_days", 365) for a in follower_accounts]
        if ages:
            age_std = std_dev(ages)
            age_mean = mean(ages)
            if age_mean > 0 and age_std / age_mean < 0.1:
                indicators.append("Followers all created in same time window")

        # Check for nearly identical follower/following counts among followers
        follow_counts = [a.get("following", 100) for a in follower_accounts]
        count_cov = coefficient_of_variation(follow_counts) if follow_counts else 1.0
        if count_cov < 0.05:
            indicators.append("Followers have nearly identical following counts")

        # Zero-post followers
        zero_post = sum(1 for a in follower_accounts if a.get("post_count", 1) == 0)
        if zero_post / len(follower_accounts) > 0.3:
            indicators.append(f"{zero_post/len(follower_accounts):.0%} of followers have no posts")

        clustering_score = min(1.0, len(indicators) * 0.35)

        return {
            "clustering_score": round(clustering_score, 4),
            "coordination_indicators": indicators,
            "zero_post_follower_ratio": round(zero_post / max(1, len(follower_accounts)), 4)
        }

    # ─────────────────────────────────────────────────────────────────────────

    def _compute_ai_probability(
        self,
        ratio: Dict,
        follower_quality: Dict,
        growth: Dict,
        clustering: Dict,
        followers: int,
        following: int,
        account_age: int,
        mutual_ratio: Optional[float]
    ) -> float:
        """Compute synthetic probability from network signals."""
        signals = []
        weights = []

        # Ratio anomaly
        signals.append(ratio.get("ratio_anomaly_score", 0.5))
        weights.append(0.20)

        # Growth anomaly
        signals.append(ratio.get("growth_anomaly", 0.5))
        weights.append(0.15)

        # Follower quality
        quality = follower_quality.get("quality_score", 0.5)
        signals.append(1.0 - quality)  # Low quality = high AI probability
        weights.append(0.25)

        # Bot follower ratio
        bot_ratio = follower_quality.get("bot_follower_ratio", 0.0)
        signals.append(bot_ratio)
        weights.append(0.20)

        # Clustering
        signals.append(clustering.get("clustering_score", 0.5))
        weights.append(0.15)

        # Growth pattern anomaly
        signals.append(growth.get("growth_anomaly", 0.40))
        weights.append(0.05)

        total_weight = sum(weights) or 1.0
        return clamp(sum(s * w for s, w in zip(signals, weights)) / total_weight)
