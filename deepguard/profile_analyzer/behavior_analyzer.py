"""
Behavior Analyzer
=================
Analyzes social media posting patterns, timing, and engagement metrics
for synthetic/bot account detection.

Key bot/synthetic profile behavioral signatures:
- Posts at unnaturally regular intervals (automation)
- Posting activity doesn't follow human circadian rhythms
- Engagement ratios that don't match organic patterns
- Content repetition and recycling
- Activity spikes that align with coordinated campaigns

Author: Edward Marez
License: MIT
"""

import math
from typing import Dict, List, Optional, Tuple
from datetime import datetime
from deepguard.utils import mean, std_dev, clamp, entropy, coefficient_of_variation


class BehaviorAnalyzer:
    """
    Analyzes posting behavior patterns for synthetic account detection.

    Metrics:
    - Posting interval regularity
    - Temporal distribution (hour-of-day, day-of-week)
    - Engagement ratio anomalies
    - Content diversity over time
    - Activity burst patterns
    """

    def analyze(self, profile_data: Dict) -> Dict:
        """
        Analyze behavioral patterns from profile JSON data.

        Expected profile_data structure:
        {
            "posts": [
                {"timestamp": "ISO8601", "content": "text", "likes": N, "shares": N},
                ...
            ],
            "followers": N,
            "following": N,
            "account_age_days": N
        }
        """
        posts = profile_data.get("posts", [])
        followers = profile_data.get("followers", 0)
        following = profile_data.get("following", 0)
        account_age_days = profile_data.get("account_age_days", 365)
        # Use declared post_count if provided (may differ from sample posts list)
        declared_post_count = profile_data.get("post_count", None)

        if not posts and not declared_post_count:
            return self._no_posts_result(followers, following, account_age_days)

        timing_result = self._analyze_posting_timing(posts)
        engagement_result = self._analyze_engagement(posts, followers)
        content_result = self._analyze_content_patterns(posts)
        velocity_result = self._analyze_posting_velocity(
            posts, account_age_days, declared_post_count
        )

        ai_prob = self._compute_ai_probability(
            timing_result, engagement_result, content_result, velocity_result,
            followers, following, account_age_days
        )

        return {
            "ai_probability": round(ai_prob, 4),
            "timing_analysis": timing_result,
            "engagement_analysis": engagement_result,
            "content_patterns": content_result,
            "posting_velocity": velocity_result,
            "post_count": len(posts)
        }

    # ─────────────────────────────────────────────────────────────────────────
    # Timing Analysis
    # ─────────────────────────────────────────────────────────────────────────

    def _analyze_posting_timing(self, posts: List[Dict]) -> Dict:
        """Analyze when posts are made for automation signatures."""
        timestamps = []
        for post in posts:
            ts = post.get("timestamp", "")
            if ts:
                try:
                    dt = datetime.fromisoformat(ts.replace('Z', '+00:00'))
                    timestamps.append(dt)
                except (ValueError, AttributeError):
                    pass

        if len(timestamps) < 3:
            return {"regularity": 0.5, "human_hours_ratio": 0.5, "interval_cov": 0.5}

        timestamps.sort()

        # Compute intervals between posts (in minutes)
        intervals = []
        for i in range(1, len(timestamps)):
            delta = (timestamps[i] - timestamps[i-1]).total_seconds() / 60
            if delta > 0:
                intervals.append(delta)

        interval_cov = coefficient_of_variation(intervals) if intervals else 0.5
        # Low CoV = very regular posting = bot indicator
        regularity = 1.0 / (1.0 + interval_cov)

        # Hour-of-day distribution
        hours = [dt.hour for dt in timestamps]
        hour_counts = [0] * 24
        for h in hours:
            hour_counts[h] += 1

        # Human active hours: 6am-11pm (roughly)
        human_hours = sum(hour_counts[6:23])
        bot_hours = sum(hour_counts[0:6]) + hour_counts[23]
        total = sum(hour_counts) or 1
        human_hours_ratio = human_hours / total

        # Hour distribution entropy: uniform = bot, peaked at waking hours = human
        hour_probs = [c / total for c in hour_counts if c > 0]
        hour_entropy = entropy(hour_probs) if hour_probs else 0.0

        # Bot accounts often post uniformly across 24h (high entropy for hours)
        # Human accounts post mostly during waking hours (lower entropy)

        return {
            "regularity": round(regularity, 4),
            "interval_cov": round(interval_cov, 4),
            "mean_interval_minutes": round(mean(intervals), 2) if intervals else 0,
            "std_interval_minutes": round(std_dev(intervals), 2) if intervals else 0,
            "human_hours_ratio": round(human_hours_ratio, 4),
            "hour_entropy": round(hour_entropy, 4),
            "posts_analyzed": len(timestamps)
        }

    # ─────────────────────────────────────────────────────────────────────────
    # Engagement Analysis
    # ─────────────────────────────────────────────────────────────────────────

    def _analyze_engagement(self, posts: List[Dict], followers: int) -> Dict:
        """Analyze engagement ratios for synthetic indicator patterns."""
        like_ratios = []
        share_ratios = []
        comment_ratios = []

        for post in posts:
            likes = post.get("likes", 0)
            shares = post.get("shares", 0)
            comments = post.get("comments", 0)

            if followers > 0:
                like_ratios.append(likes / followers)
                share_ratios.append(shares / followers)
                comment_ratios.append(comments / followers)

        if not like_ratios:
            return {"engagement_anomaly": 0.5, "mean_engagement_rate": 0.0}

        mean_likes = mean(like_ratios)
        like_cov = coefficient_of_variation(like_ratios)

        # Engagement anomaly signals:
        # 1. All posts get exactly the same engagement = bot network
        # 2. Engagement rate too high for follower count = purchased engagement
        # 3. Zero engagement on all posts = fake account with no real followers

        # Suspiciously uniform engagement
        uniform_engagement = 1.0 / (1.0 + like_cov * 5)

        # Engagement rate vs follower count (typical: 1-5% for real accounts)
        if followers > 10000:
            expected_engagement = 0.02  # 2%
        elif followers > 1000:
            expected_engagement = 0.04
        else:
            expected_engagement = 0.08

        engagement_ratio = mean_likes / expected_engagement if expected_engagement > 0 else 1.0
        engagement_anomaly = abs(math.log10(max(0.001, engagement_ratio))) / 2  # Deviation from expected

        return {
            "engagement_anomaly": round(min(1.0, engagement_anomaly), 4),
            "mean_engagement_rate": round(mean_likes, 6),
            "engagement_uniformity": round(uniform_engagement, 4),
            "like_cov": round(like_cov, 4),
            "zero_engagement_posts": sum(1 for r in like_ratios if r < 0.001)
        }

    # ─────────────────────────────────────────────────────────────────────────
    # Content Pattern Analysis
    # ─────────────────────────────────────────────────────────────────────────

    def _analyze_content_patterns(self, posts: List[Dict]) -> Dict:
        """Analyze content diversity and repetition patterns."""
        contents = [post.get("content", "") for post in posts if post.get("content")]
        if not contents:
            return {"content_diversity": 0.5, "repetition_score": 0.5}

        # Word-level diversity across all posts
        all_words = []
        post_word_sets = []
        for content in contents:
            words = set(content.lower().split())
            post_word_sets.append(words)
            all_words.extend(words)

        if not all_words:
            return {"content_diversity": 0.5, "repetition_score": 0.0}

        unique_words = len(set(all_words))
        total_words = len(all_words)
        diversity = unique_words / total_words if total_words > 0 else 0.5

        # Jaccard similarity between consecutive posts (high = repetitive = bot)
        similarities = []
        for i in range(1, len(post_word_sets)):
            a = post_word_sets[i-1]
            b = post_word_sets[i]
            if a or b:
                jaccard = len(a & b) / len(a | b)
                similarities.append(jaccard)

        mean_similarity = mean(similarities) if similarities else 0.0

        # Check for hashtag repetition
        import re
        hashtag_sets = []
        for content in contents:
            hashtags = set(re.findall(r'#\w+', content.lower()))
            if hashtags:
                hashtag_sets.append(hashtags)

        if len(hashtag_sets) > 1:
            # High overlap in hashtags = likely coordinated/bot
            common_tags = hashtag_sets[0]
            for hs in hashtag_sets[1:]:
                common_tags = common_tags & hs
            hashtag_overlap = len(common_tags) / max(1, len(hashtag_sets[0]))
        else:
            hashtag_overlap = 0.0

        return {
            "content_diversity": round(diversity, 4),
            "mean_post_similarity": round(mean_similarity, 4),
            "repetition_score": round(mean_similarity, 4),
            "hashtag_overlap": round(hashtag_overlap, 4),
            "posts_analyzed": len(contents)
        }

    # ─────────────────────────────────────────────────────────────────────────
    # Posting Velocity Analysis
    # ─────────────────────────────────────────────────────────────────────────

    def _analyze_posting_velocity(
        self, posts: List[Dict], account_age_days: int,
        declared_post_count: Optional[int] = None
    ) -> Dict:
        """Analyze posting velocity — bots post more than humans."""
        if account_age_days <= 0:
            account_age_days = 1

        # Use declared_post_count if provided (profile may only include sample posts)
        effective_count = declared_post_count if declared_post_count is not None else len(posts)
        posts_per_day = effective_count / account_age_days

        # Typical human activity: 1-5 posts/day on social media
        # Bot accounts: often > 20 posts/day or very regular exact counts
        if posts_per_day > 50:
            velocity_anomaly = 0.95
            description = f"Extremely high posting rate: {posts_per_day:.1f} posts/day"
        elif posts_per_day > 20:
            velocity_anomaly = 0.75
            description = f"Very high posting rate: {posts_per_day:.1f} posts/day"
        elif posts_per_day > 10:
            velocity_anomaly = 0.55
            description = f"High posting rate: {posts_per_day:.1f} posts/day"
        elif posts_per_day > 5:
            velocity_anomaly = 0.35
            description = f"Elevated posting rate: {posts_per_day:.1f} posts/day"
        else:
            velocity_anomaly = 0.15
            description = f"Normal posting rate: {posts_per_day:.1f} posts/day"

        return {
            "posts_per_day": round(posts_per_day, 2),
            "velocity_anomaly": round(velocity_anomaly, 4),
            "total_posts": effective_count,
            "account_age_days": account_age_days,
            "description": description
        }

    # ─────────────────────────────────────────────────────────────────────────
    # AI Probability
    # ─────────────────────────────────────────────────────────────────────────

    def _compute_ai_probability(
        self,
        timing: Dict,
        engagement: Dict,
        content: Dict,
        velocity: Dict,
        followers: int,
        following: int,
        account_age_days: int
    ) -> float:
        """Compute AI/synthetic probability from behavioral signals."""
        signals = []
        weights = []

        # Timing regularity
        signals.append(timing.get("regularity", 0.5))
        weights.append(0.20)

        # Abnormal posting hours (active 24/7 = bot)
        human_hours = timing.get("human_hours_ratio", 0.7)
        if human_hours < 0.50:  # More than half of posts outside normal hours
            signals.append(0.75)
        else:
            signals.append(0.25)
        weights.append(0.15)

        # Engagement anomaly
        signals.append(engagement.get("engagement_anomaly", 0.5))
        weights.append(0.15)

        # Engagement uniformity (bots get uniform engagement from bot networks)
        signals.append(engagement.get("engagement_uniformity", 0.5))
        weights.append(0.10)

        # Content repetition
        signals.append(content.get("repetition_score", 0.5))
        weights.append(0.15)

        # Posting velocity
        signals.append(velocity.get("velocity_anomaly", 0.3))
        weights.append(0.15)

        # Follower/following ratio (bought followers: very high ratio)
        ff_ratio = followers / max(1, following)
        if ff_ratio > 100:
            signals.append(0.80)
        elif ff_ratio < 0.1:  # Following many more than follow back = new bot
            signals.append(0.65)
        elif 0.3 < ff_ratio < 5.0:  # Normal range
            signals.append(0.20)
        else:
            signals.append(0.40)
        weights.append(0.10)

        total_weight = sum(weights) or 1.0
        return clamp(sum(s * w for s, w in zip(signals, weights)) / total_weight)

    def _no_posts_result(self, followers: int, following: int, age_days: int) -> Dict:
        """Result when no posts are available."""
        ff_ratio = followers / max(1, following)
        # Even without posts, can analyze follower ratio
        if ff_ratio > 50 or ff_ratio < 0.05:
            ai_prob = 0.65
        else:
            ai_prob = 0.40

        return {
            "ai_probability": round(ai_prob, 4),
            "timing_analysis": {"regularity": 0.5, "human_hours_ratio": 0.5},
            "engagement_analysis": {"engagement_anomaly": 0.5},
            "content_patterns": {"content_diversity": 0.5},
            "posting_velocity": {"posts_per_day": 0.0, "velocity_anomaly": 0.0},
            "post_count": 0,
            "follower_following_ratio": round(ff_ratio, 2)
        }
