"""
Burstiness Analyzer
====================
Measures sentence length variance, paragraph structure variance,
and punctuation diversity.

KEY INSIGHT: Human writing exhibits "burstiness" — high variance in
sentence lengths, punctuation usage, and paragraph structure.
AI-generated text is unnaturally uniform, producing low burstiness scores.

This is one of the most reliable statistical differentiators between
human and machine-generated text.

Author: Edward Marez
License: MIT
"""

import re
import math
from typing import Dict, List, Tuple
from deepguard.utils import (
    tokenize_sentences, tokenize_words, tokenize_paragraphs,
    mean, std_dev, variance, coefficient_of_variation,
    entropy, count_syllables, clamp
)


class BurstinessAnalyzer:
    """
    Measures writing burstiness — the natural variation in human prose.

    Metrics computed:
    - Sentence length burstiness (words per sentence std/mean)
    - Paragraph length variance
    - Punctuation diversity
    - Readability score variance (Flesch-Kincaid)
    - Lexical density variation
    - Sentence opening diversity
    """

    # Thresholds calibrated from empirical human vs AI text studies
    HUMAN_BURSTINESS_MIN = 0.45   # CoV of sentence lengths
    AI_BURSTINESS_MAX = 0.25      # CoV typical for AI text

    def analyze(self, text: str) -> Dict:
        """
        Full burstiness analysis.

        Returns dict with:
            - burstiness_score: float 0.0-1.0 (1.0 = highly bursty = human)
            - ai_probability: float 0.0-1.0
            - sentence_metrics: dict
            - paragraph_metrics: dict
            - punctuation_metrics: dict
            - readability_metrics: dict
        """
        sentences = tokenize_sentences(text)
        paragraphs = tokenize_paragraphs(text)

        if len(sentences) < 3:
            return self._insufficient_text()

        sentence_metrics = self._analyze_sentence_lengths(sentences)
        para_metrics = self._analyze_paragraph_lengths(paragraphs)
        punct_metrics = self._analyze_punctuation(text, sentences)
        readability_metrics = self._analyze_readability_variance(sentences)
        opening_metrics = self._analyze_sentence_openings(sentences)

        # Composite burstiness score (0=uniform/AI, 1=bursty/human)
        bs = self._compute_burstiness_score(
            sentence_metrics, para_metrics, punct_metrics,
            readability_metrics, opening_metrics
        )
        ai_prob = 1.0 - bs  # low burstiness → high AI probability

        return {
            "burstiness_score": round(bs, 4),
            "ai_probability": round(ai_prob, 4),
            "sentence_metrics": sentence_metrics,
            "paragraph_metrics": para_metrics,
            "punctuation_metrics": punct_metrics,
            "readability_metrics": readability_metrics,
            "opening_metrics": opening_metrics,
            "sentence_count": len(sentences),
            "paragraph_count": len(paragraphs)
        }

    def score_for_detection(self, text: str) -> float:
        """Return 0–100 AI-detection score from burstiness analysis."""
        result = self.analyze(text)
        return round(result["ai_probability"] * 100, 2)

    # ─────────────────────────────────────────────────────────────────────────
    # Sentence Length Analysis
    # ─────────────────────────────────────────────────────────────────────────

    def _analyze_sentence_lengths(self, sentences: List[str]) -> Dict:
        """Analyze variance in sentence word counts."""
        lengths = [len(tokenize_words(s)) for s in sentences]
        if not lengths:
            return {}

        m = mean(lengths)
        sd = std_dev(lengths)
        cov = coefficient_of_variation(lengths)

        # Burstiness parameter B = (σ - μ) / (σ + μ) range [-1, 1]
        # B=1 → extremely bursty, B=-1 → perfectly regular
        if m + sd > 0:
            burstiness_param = (sd - m) / (sd + m)
        else:
            burstiness_param = -1.0

        # Distribution shape analysis
        sorted_lengths = sorted(lengths)
        range_val = max(lengths) - min(lengths) if lengths else 0
        iqr = self._interquartile_range(sorted_lengths)

        return {
            "mean_words_per_sentence": round(m, 2),
            "std_words_per_sentence": round(sd, 2),
            "coefficient_of_variation": round(cov, 4),
            "burstiness_parameter": round(burstiness_param, 4),
            "min_sentence_words": min(lengths),
            "max_sentence_words": max(lengths),
            "range": range_val,
            "iqr": round(iqr, 2),
            "short_sentences": sum(1 for l in lengths if l <= 8),
            "long_sentences": sum(1 for l in lengths if l >= 25),
            "very_short_ratio": round(sum(1 for l in lengths if l <= 5) / len(lengths), 4)
        }

    def _interquartile_range(self, sorted_vals: List[float]) -> float:
        """Calculate IQR of a sorted list."""
        n = len(sorted_vals)
        if n < 4:
            return 0.0
        q1 = sorted_vals[n // 4]
        q3 = sorted_vals[3 * n // 4]
        return q3 - q1

    # ─────────────────────────────────────────────────────────────────────────
    # Paragraph Length Analysis
    # ─────────────────────────────────────────────────────────────────────────

    def _analyze_paragraph_lengths(self, paragraphs: List[str]) -> Dict:
        """Analyze variance in paragraph lengths."""
        if len(paragraphs) < 2:
            return {"cov_paragraph_words": 0.0, "paragraph_count": len(paragraphs)}

        para_word_counts = [len(tokenize_words(p)) for p in paragraphs]
        para_sentence_counts = [len(tokenize_sentences(p)) for p in paragraphs]

        return {
            "mean_para_words": round(mean(para_word_counts), 2),
            "std_para_words": round(std_dev(para_word_counts), 2),
            "cov_paragraph_words": round(coefficient_of_variation(para_word_counts), 4),
            "mean_para_sentences": round(mean(para_sentence_counts), 2),
            "cov_paragraph_sentences": round(coefficient_of_variation(para_sentence_counts), 4),
            "paragraph_count": len(paragraphs),
            "single_sentence_paragraphs": sum(1 for c in para_sentence_counts if c == 1)
        }

    # ─────────────────────────────────────────────────────────────────────────
    # Punctuation Analysis
    # ─────────────────────────────────────────────────────────────────────────

    def _analyze_punctuation(self, text: str, sentences: List[str]) -> Dict:
        """Analyze punctuation diversity and distribution."""
        # Count punctuation types
        punct_counts = {
            'comma': text.count(','),
            'semicolon': text.count(';'),
            'colon': text.count(':'),
            'exclamation': text.count('!'),
            'question': text.count('?'),
            'dash': text.count('—') + text.count('–') + text.count(' - '),
            'ellipsis': text.count('...') + text.count('…'),
            'parenthesis': text.count('(') + text.count(')'),
            'quote': text.count('"') + text.count('"') + text.count('"')
        }

        total_punct = sum(punct_counts.values())
        word_count = len(tokenize_words(text))

        # Diversity: how many different types of punctuation are used
        types_used = sum(1 for v in punct_counts.values() if v > 0)
        punct_diversity = types_used / len(punct_counts) if punct_counts else 0

        # Entropy of punctuation distribution
        if total_punct > 0:
            probs = [v / total_punct for v in punct_counts.values() if v > 0]
            punct_entropy = entropy(probs)
        else:
            punct_entropy = 0.0

        # Sentence-ending diversity
        ending_chars = []
        for s in sentences:
            s = s.strip()
            if s:
                ending_chars.append(s[-1] if s[-1] in '.!?' else '.')
        ending_dist = {'.': 0, '!': 0, '?': 0}
        for c in ending_chars:
            if c in ending_dist:
                ending_dist[c] += 1
        ending_probs = [v / len(ending_chars) for v in ending_dist.values() if len(ending_chars) > 0 and v > 0]
        ending_entropy = entropy(ending_probs) if ending_probs else 0.0

        return {
            "punctuation_counts": punct_counts,
            "punctuation_diversity": round(punct_diversity, 4),
            "punctuation_entropy": round(punct_entropy, 4),
            "ending_entropy": round(ending_entropy, 4),
            "comma_per_sentence": round(punct_counts['comma'] / max(1, len(sentences)), 3),
            "exclamation_ratio": round(punct_counts['exclamation'] / max(1, len(sentences)), 3),
            "question_ratio": round(punct_counts['question'] / max(1, len(sentences)), 3),
            "punct_per_100_words": round(total_punct / max(1, word_count) * 100, 2)
        }

    # ─────────────────────────────────────────────────────────────────────────
    # Readability Variance Analysis
    # ─────────────────────────────────────────────────────────────────────────

    def _analyze_readability_variance(self, sentences: List[str]) -> Dict:
        """
        Compute Flesch-Kincaid readability for each sentence and measure variance.
        AI text has consistently similar readability; humans vary.
        """
        scores = []
        for s in sentences:
            words = tokenize_words(s)
            if len(words) < 3:
                continue
            syllables = sum(count_syllables(w) for w in words)
            # Flesch Reading Ease
            fre = 206.835 - 1.015 * len(words) - 84.6 * (syllables / max(1, len(words)))
            fre = max(-100, min(200, fre))  # clamp to reasonable range
            scores.append(fre)

        if len(scores) < 2:
            return {"readability_variance": 0.0, "readability_cov": 0.0}

        return {
            "mean_readability": round(mean(scores), 2),
            "readability_std": round(std_dev(scores), 2),
            "readability_cov": round(coefficient_of_variation([abs(s) for s in scores]), 4),
            "min_readability": round(min(scores), 2),
            "max_readability": round(max(scores), 2),
            "readability_range": round(max(scores) - min(scores), 2)
        }

    # ─────────────────────────────────────────────────────────────────────────
    # Sentence Opening Analysis
    # ─────────────────────────────────────────────────────────────────────────

    def _analyze_sentence_openings(self, sentences: List[str]) -> Dict:
        """
        Analyze diversity of sentence-opening words and patterns.
        AI often starts sentences with similar structure (Furthermore, Additionally, etc.)
        """
        if not sentences:
            return {}

        # Get first word of each sentence
        first_words = []
        for s in sentences:
            words = tokenize_words(s)
            if words:
                first_words.append(words[0].lower())

        if not first_words:
            return {}

        unique_openers = len(set(first_words))
        opener_diversity = unique_openers / len(first_words)

        # AI connector words (overused by LLMs)
        ai_connectors = {
            "furthermore", "additionally", "moreover", "however", "therefore",
            "consequently", "nevertheless", "nonetheless", "subsequently", "importantly",
            "notably", "significantly", "essentially", "ultimately", "overall",
            "in", "by", "as", "this", "the", "it", "these", "those", "such"
        }
        ai_opener_count = sum(1 for w in first_words if w in ai_connectors)
        ai_opener_ratio = ai_opener_count / max(1, len(first_words))

        # Count repetition of exact same opener
        from collections import Counter
        opener_counts = Counter(first_words)
        max_repeat = max(opener_counts.values()) if opener_counts else 1
        max_repeat_word = opener_counts.most_common(1)[0][0] if opener_counts else ""

        return {
            "opener_diversity": round(opener_diversity, 4),
            "unique_openers": unique_openers,
            "total_sentences": len(sentences),
            "ai_connector_ratio": round(ai_opener_ratio, 4),
            "max_opener_repetition": max_repeat,
            "most_repeated_opener": max_repeat_word,
            "opener_entropy": round(entropy([c / len(first_words) for c in opener_counts.values()]), 4)
        }

    # ─────────────────────────────────────────────────────────────────────────
    # Composite Score
    # ─────────────────────────────────────────────────────────────────────────

    def _compute_burstiness_score(
        self,
        sentence_metrics: Dict,
        para_metrics: Dict,
        punct_metrics: Dict,
        readability_metrics: Dict,
        opening_metrics: Dict
    ) -> float:
        """
        Compute unified burstiness score 0.0 (AI/uniform) to 1.0 (human/bursty).
        """
        components = []
        weights = []

        # 1. Sentence length coefficient of variation (weight: 35%)
        cov = sentence_metrics.get("coefficient_of_variation", 0.0)
        # Human: cov > 0.45, AI: cov < 0.25
        sent_score = clamp((cov - 0.15) / (0.60 - 0.15), 0.0, 1.0)
        components.append(sent_score)
        weights.append(0.35)

        # 2. Burstiness parameter (weight: 20%)
        bp = sentence_metrics.get("burstiness_parameter", -1.0)
        bp_score = clamp((bp + 1.0) / 2.0, 0.0, 1.0)
        components.append(bp_score)
        weights.append(0.20)

        # 3. Paragraph variance (weight: 15%)
        para_cov = para_metrics.get("cov_paragraph_words", 0.0)
        para_score = clamp((para_cov - 0.1) / (0.8 - 0.1), 0.0, 1.0)
        components.append(para_score)
        weights.append(0.15)

        # 4. Punctuation diversity (weight: 10%)
        punct_div = punct_metrics.get("punctuation_diversity", 0.0)
        punct_score = clamp(punct_div / 0.7, 0.0, 1.0)
        components.append(punct_score)
        weights.append(0.10)

        # 5. Readability variance (weight: 10%)
        read_cov = readability_metrics.get("readability_cov", 0.0)
        read_score = clamp((read_cov - 0.05) / (0.5 - 0.05), 0.0, 1.0)
        components.append(read_score)
        weights.append(0.10)

        # 6. Opener diversity (weight: 10%)
        opener_div = opening_metrics.get("opener_diversity", 0.5)
        ai_connector_ratio = opening_metrics.get("ai_connector_ratio", 0.0)
        open_score = clamp(opener_div - ai_connector_ratio * 0.5, 0.0, 1.0)
        components.append(open_score)
        weights.append(0.10)

        # Weighted sum
        total_weight = sum(weights)
        score = sum(c * w for c, w in zip(components, weights)) / total_weight

        # Penalty for very short range (sure sign of AI)
        range_val = sentence_metrics.get("range", 0)
        if range_val < 8 and sentence_metrics.get("mean_words_per_sentence", 0) > 10:
            score *= 0.7  # significant penalty for unnaturally narrow range

        return clamp(score, 0.0, 1.0)

    def _insufficient_text(self) -> Dict:
        return {
            "burstiness_score": 0.5,
            "ai_probability": 0.5,
            "sentence_metrics": {},
            "paragraph_metrics": {},
            "punctuation_metrics": {},
            "readability_metrics": {},
            "opening_metrics": {},
            "sentence_count": 0,
            "paragraph_count": 0,
            "error": "insufficient_text"
        }
