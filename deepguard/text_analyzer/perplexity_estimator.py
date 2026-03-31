"""
Perplexity Estimator
====================
Estimates text perplexity using pre-computed English n-gram models.

AI-generated text tends to have LOWER perplexity than human-written text
because language models inherently select high-probability continuations.
Human writers take unexpected paths, producing higher perplexity scores.

Author: Edward Marez
License: MIT
"""

import math
import re
from typing import Dict, List, Optional, Tuple
from deepguard.utils import load_model, tokenize_words, log_safe, mean, std_dev


class PerplexityEstimator:
    """
    Estimates text perplexity against a reference English corpus model.

    Perplexity is a measurement of how "surprised" a language model is by a text.
    Human text surprises models more (higher perplexity) than AI-generated text,
    which stays close to likely continuations.

    Score interpretation:
        - Very low perplexity (< 50) → AI-generated (highly predictable)
        - Moderate (50-200) → ambiguous
        - High (> 200) → likely human-written
    """

    def __init__(self, ngram_order: int = 2):
        if ngram_order not in range(2, 6):
            raise ValueError("ngram_order must be between 2 and 5")
        self.ngram_order = ngram_order
        self._model: Optional[Dict] = None
        self._load_model()

    def _load_model(self):
        """Load pre-computed n-gram frequencies."""
        try:
            self._model = load_model("english_ngrams.json")
        except FileNotFoundError:
            # Fallback: build minimal in-memory model
            self._model = self._build_fallback_model()

    def _build_fallback_model(self) -> Dict:
        """Build a minimal fallback model when JSON files are unavailable."""
        common = [
            "the", "be", "to", "of", "and", "a", "in", "that", "have", "it",
            "for", "not", "on", "with", "he", "as", "you", "do", "at", "this",
            "but", "his", "by", "from", "they", "we", "say", "her", "she", "or",
            "an", "will", "my", "one", "all", "would", "there", "their", "what",
            "so", "up", "out", "if", "about", "who", "get", "which", "go", "me"
        ]
        total = len(common)
        word_freq = {}
        for i, w in enumerate(common):
            rank = i + 1
            freq = 1.0 / (rank * math.log(1.78 * total))
            word_freq[w] = freq
        return {
            "word_unigrams": word_freq,
            "char_bigrams": {},
            "word_bigrams": {},
            "vocab_size": 10000,
            "smoothing_alpha": 0.01
        }

    # ─────────────────────────────────────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────────────────────────────────────

    def estimate(self, text: str) -> Dict:
        """
        Estimate perplexity of the given text.

        Returns a dict with:
            - word_perplexity: float — word-level perplexity
            - char_perplexity: float — character-level perplexity
            - cross_entropy: float — bits per word
            - ai_probability: float 0.0–1.0 — probability of AI generation
            - ngram_coverage: float — fraction of text covered by model
        """
        words = tokenize_words(text)
        if len(words) < 5:
            return self._insufficient_text()

        word_pp = self._word_perplexity(words)
        char_pp = self._char_perplexity(text)
        cross_ent = math.log2(word_pp) if word_pp > 0 else 0.0
        coverage = self._ngram_coverage(words)
        ai_prob = self._perplexity_to_ai_probability(word_pp, char_pp)

        return {
            "word_perplexity": round(word_pp, 2),
            "char_perplexity": round(char_pp, 2),
            "cross_entropy": round(cross_ent, 4),
            "ai_probability": round(ai_prob, 4),
            "ngram_coverage": round(coverage, 4),
            "word_count": len(words),
            "ngram_order": self.ngram_order
        }

    def score_for_detection(self, text: str) -> float:
        """
        Return a 0–100 AI-detection score based on perplexity.
        Higher = more likely AI-generated.
        """
        result = self.estimate(text)
        return round(result["ai_probability"] * 100, 2)

    # ─────────────────────────────────────────────────────────────────────────
    # Word-level perplexity
    # ─────────────────────────────────────────────────────────────────────────

    def _word_perplexity(self, words: List[str]) -> float:
        """Calculate word-level perplexity using unigram + bigram model."""
        unigrams = self._model.get("word_unigrams", {})
        bigrams = self._model.get("word_bigrams", {})
        vocab_size = self._model.get("vocab_size", 10000)
        alpha = self._model.get("smoothing_alpha", 0.01)

        log_prob_sum = 0.0
        n = len(words)

        for i, word in enumerate(words):
            if self.ngram_order >= 2 and i > 0:
                bigram = f"{words[i-1]} {word}"
                bg_prob = bigrams.get(bigram, 0.0)
                ug_prob = unigrams.get(word, 0.0)
                # Linear interpolation: 60% bigram, 40% unigram
                if bg_prob > 0:
                    prob = 0.6 * bg_prob + 0.4 * (ug_prob if ug_prob > 0 else alpha / vocab_size)
                else:
                    prob = ug_prob if ug_prob > 0 else alpha / vocab_size
            else:
                prob = unigrams.get(word, alpha / vocab_size)

            log_prob_sum += log_safe(prob)

        if n == 0:
            return 1000.0
        avg_log_prob = log_prob_sum / n
        return math.exp(-avg_log_prob)

    # ─────────────────────────────────────────────────────────────────────────
    # Character-level perplexity
    # ─────────────────────────────────────────────────────────────────────────

    def _char_perplexity(self, text: str) -> float:
        """Calculate character-level perplexity using bigram model."""
        char_bigrams = self._model.get("char_bigrams", {})
        if not char_bigrams:
            return 100.0  # default if no model

        text_lower = text.lower()
        chars = [c for c in text_lower if c.isalpha() or c == ' ']
        if len(chars) < 4:
            return 100.0

        log_prob_sum = 0.0
        n = 0
        uniform_prob = 1.0 / 27  # 26 letters + space, smoothing

        for i in range(1, len(chars)):
            bigram = chars[i-1] + chars[i]
            prob = char_bigrams.get(bigram, uniform_prob * 0.1)
            log_prob_sum += log_safe(prob)
            n += 1

        if n == 0:
            return 100.0
        avg_log_prob = log_prob_sum / n
        return math.exp(-avg_log_prob)

    # ─────────────────────────────────────────────────────────────────────────
    # Coverage and calibration
    # ─────────────────────────────────────────────────────────────────────────

    def _ngram_coverage(self, words: List[str]) -> float:
        """Calculate fraction of words covered by the model vocabulary."""
        if not words:
            return 0.0
        unigrams = self._model.get("word_unigrams", {})
        covered = sum(1 for w in words if w in unigrams)
        return covered / len(words)

    def _perplexity_to_ai_probability(self, word_pp: float, char_pp: float) -> float:
        """
        Convert perplexity values to AI generation probability.

        Based on empirical observations:
        - AI text: word perplexity typically 30-120
        - Human text: word perplexity typically 150-500+

        Uses a sigmoid function centered at the decision boundary.
        """
        # Normalize word perplexity: below 100 = likely AI, above 200 = likely human
        # Map [30, 300] → [1.0, 0.0] AI probability
        if word_pp <= 0:
            return 0.5

        # Log-space transformation
        log_pp = math.log(max(1, word_pp))
        log_ai_threshold = math.log(80)    # below this = likely AI
        log_human_threshold = math.log(220)  # above this = likely human

        if log_pp <= log_ai_threshold:
            word_ai_prob = 0.85 + 0.15 * max(0, (log_ai_threshold - log_pp) / log_ai_threshold)
        elif log_pp >= log_human_threshold:
            word_ai_prob = 0.15 * max(0, 1 - (log_pp - log_human_threshold) / log_human_threshold)
        else:
            # Linear interpolation in log space
            t = (log_pp - log_ai_threshold) / (log_human_threshold - log_ai_threshold)
            word_ai_prob = 0.85 - 0.70 * t

        # Char perplexity contribution (minor adjustment)
        if char_pp < 20:
            char_adj = 0.05
        elif char_pp > 100:
            char_adj = -0.05
        else:
            char_adj = 0.0

        return max(0.0, min(1.0, word_ai_prob + char_adj))

    def _insufficient_text(self) -> Dict:
        """Return result for text that's too short to analyze."""
        return {
            "word_perplexity": 0.0,
            "char_perplexity": 0.0,
            "cross_entropy": 0.0,
            "ai_probability": 0.5,
            "ngram_coverage": 0.0,
            "word_count": 0,
            "ngram_order": self.ngram_order,
            "error": "insufficient_text"
        }

    # ─────────────────────────────────────────────────────────────────────────
    # Segment analysis
    # ─────────────────────────────────────────────────────────────────────────

    def analyze_segments(self, text: str, segment_size: int = 50) -> Dict:
        """
        Analyze perplexity in segments to detect local patterns.
        Returns per-segment perplexity and variance metrics.
        """
        words = tokenize_words(text)
        if len(words) < segment_size:
            return {"segments": [], "variance": 0.0, "mean_perplexity": 0.0}

        segments = []
        for i in range(0, len(words) - segment_size, segment_size // 2):
            seg_words = words[i:i + segment_size]
            pp = self._word_perplexity(seg_words)
            segments.append({"start_word": i, "perplexity": round(pp, 2)})

        perplexities = [s["perplexity"] for s in segments]
        return {
            "segments": segments,
            "variance": round(std_dev(perplexities), 2),
            "mean_perplexity": round(mean(perplexities), 2),
            "min_perplexity": round(min(perplexities) if perplexities else 0, 2),
            "max_perplexity": round(max(perplexities) if perplexities else 0, 2)
        }
