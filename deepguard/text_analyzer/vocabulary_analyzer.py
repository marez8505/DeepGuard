"""
Vocabulary Analyzer
===================
Measures Type-Token Ratio, Hapax Legomena, Yule's K, Brunet's W,
and other vocabulary richness metrics.

AI-generated text tends to have moderate, consistent vocabulary richness.
Human writing shows more extreme variation — either highly specialized
vocabulary or colloquial informality.

Author: Edward Marez
License: MIT
"""

import re
import math
from collections import Counter
from typing import Dict, List, Set, Tuple
from deepguard.utils import tokenize_words, mean, std_dev, clamp, entropy


# Common function words — excluded from richness analysis
FUNCTION_WORDS: Set[str] = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "is", "was", "are", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "will", "would",
    "could", "should", "may", "might", "shall", "must", "can", "it", "its",
    "this", "that", "these", "those", "he", "she", "they", "we", "you", "i",
    "me", "him", "her", "them", "us", "my", "your", "his", "their", "our",
    "not", "no", "so", "if", "as", "up", "out", "about", "into", "than",
    "then", "when", "where", "who", "which", "what", "how", "all", "each",
    "there", "here", "also", "just", "more", "some", "any", "one", "two",
    "said", "get", "got", "go", "went", "come", "came", "know", "think",
    "see", "look", "well", "now", "very", "much", "still", "own", "only"
}

# High-sophistication marker words (uncommon in everyday writing)
SOPHISTICATED_WORDS: Set[str] = {
    "ameliorate", "ubiquitous", "ephemeral", "paradigm", "synergy",
    "hegemony", "dichotomy", "juxtapose", "obfuscate", "efficacious",
    "paradoxical", "serendipitous", "unprecedented", "comprehensive",
    "multifaceted", "nuanced", "holistic", "proactive", "leverage",
    "optimize", "utilize", "facilitate", "implement", "robust",
    "scalable", "streamline", "innovative", "transformative", "dynamic",
    "strategic", "actionable", "synergistic", "impactful", "disruptive",
    "ascertain", "corroborate", "substantiate", "promulgate", "delineate",
    "enumerate", "elucidate", "articulate", "discern", "pursuant",
    "inherent", "pertinent", "salient", "cogent", "concise",
    "meticulous", "diligent", "proficient", "adept", "adroit"
}

# Words AI models overuse (detected by frequency vs normal English baseline)
AI_OVERUSED_WORDS: Set[str] = {
    "crucial", "important", "significant", "essential", "key",
    "note", "notably", "importantly", "furthermore", "additionally",
    "moreover", "however", "therefore", "consequently", "thus",
    "overall", "ultimately", "essentially", "effectively", "basically",
    "comprehensive", "various", "numerous", "multiple", "several",
    "ensure", "provide", "consider", "implement", "utilize",
    "leverage", "facilitate", "enhance", "optimize", "maximize",
    "seamlessly", "accordingly", "subsequently", "nevertheless",
    "nonetheless", "particularly", "specifically", "generally",
    "typically", "primarily", "mainly", "largely", "widely",
    "delve", "straightforward", "groundbreaking", "commendable",
    "invaluable", "pivotal", "paramount", "profound", "robust"
}


class VocabularyAnalyzer:
    """
    Analyzes vocabulary richness, repetition, and AI-specific word patterns.

    Metrics:
    - Type-Token Ratio (TTR): unique_words / total_words
    - Moving-Average TTR (MATTR): stabilized TTR using sliding window
    - Hapax Legomena ratio: words appearing exactly once
    - Yule's K: vocabulary richness measure independent of text length
    - Brunet's W: another length-independent richness metric
    - AI word overuse: proportion of AI-favored words
    - Phrase-level repetition: repeated n-grams
    """

    MATTR_WINDOW = 100  # words per MATTR window

    def analyze(self, text: str) -> Dict:
        """Full vocabulary richness analysis."""
        words = tokenize_words(text)
        content_words = [w for w in words if w not in FUNCTION_WORDS and len(w) > 2]

        if len(words) < 10:
            return self._insufficient_text()

        counts = Counter(words)
        content_counts = Counter(content_words)

        ttr = self._type_token_ratio(words)
        mattr = self._moving_average_ttr(words)
        hapax = self._hapax_legomena_ratio(counts)
        yule_k = self._yule_k(counts)
        brunet_w = self._brunet_w(words, counts)
        ai_word_ratio = self._ai_overuse_ratio(counts, words)
        sophisticated_ratio = self._sophisticated_word_ratio(content_counts, content_words)
        repetition = self._phrase_repetition(words)
        lexical_density = self._lexical_density(words, content_words)

        ai_prob = self._compute_ai_probability(
            ttr, mattr, hapax, yule_k, ai_word_ratio, repetition, content_words
        )

        return {
            "ai_probability": round(ai_prob, 4),
            "type_token_ratio": round(ttr, 4),
            "mattr": round(mattr, 4),
            "hapax_legomena_ratio": round(hapax, 4),
            "yule_k": round(yule_k, 2),
            "brunet_w": round(brunet_w, 2),
            "ai_overuse_ratio": round(ai_word_ratio, 4),
            "sophisticated_word_ratio": round(sophisticated_ratio, 4),
            "phrase_repetition_score": round(repetition, 4),
            "lexical_density": round(lexical_density, 4),
            "total_words": len(words),
            "unique_words": len(counts),
            "ai_overused_words_found": self._find_ai_overused(counts)
        }

    def score_for_detection(self, text: str) -> float:
        """Return 0–100 AI-detection score from vocabulary analysis."""
        result = self.analyze(text)
        return round(result["ai_probability"] * 100, 2)

    # ─────────────────────────────────────────────────────────────────────────
    # Core Metrics
    # ─────────────────────────────────────────────────────────────────────────

    def _type_token_ratio(self, words: List[str]) -> float:
        """Classic TTR: unique / total. Biased by length."""
        if not words:
            return 0.0
        return len(set(words)) / len(words)

    def _moving_average_ttr(self, words: List[str]) -> float:
        """
        Moving Average TTR (MATTR) — length-independent TTR using sliding window.
        Calculates TTR over fixed-length windows and averages.
        """
        window = self.MATTR_WINDOW
        if len(words) < window:
            return self._type_token_ratio(words)

        ttrs = []
        for i in range(len(words) - window + 1):
            window_words = words[i:i + window]
            ttrs.append(len(set(window_words)) / window)

        return mean(ttrs) if ttrs else 0.0

    def _hapax_legomena_ratio(self, counts: Counter) -> float:
        """
        Hapax legomena: words appearing exactly once.
        Humans use more unique, once-only words; AI text is more repetitive.
        Higher hapax ratio → more human-like.
        """
        if not counts:
            return 0.0
        hapax_count = sum(1 for v in counts.values() if v == 1)
        return hapax_count / len(counts)

    def _yule_k(self, counts: Counter) -> float:
        """
        Yule's K — vocabulary richness constant.
        Lower K → richer vocabulary.
        Formula: K = 10^4 * (Σ V(m,N) * m^2 - N) / N^2
        where V(m,N) is number of words appearing exactly m times.
        """
        if not counts:
            return 0.0
        n = sum(counts.values())
        if n == 0:
            return 0.0

        m_counts = Counter(counts.values())
        sum_m2 = sum(m2 * (m ** 2) for m, m2 in m_counts.items())

        if n ** 2 == 0:
            return 0.0
        k = 10000 * (sum_m2 - n) / (n ** 2)
        return max(0.0, k)

    def _brunet_w(self, words: List[str], counts: Counter) -> float:
        """
        Brunet's W — vocabulary richness independent of text length.
        W = N^(V^(-0.172)) where N = tokens, V = types.
        Lower W → richer vocabulary.
        """
        n = len(words)
        v = len(counts)
        if n == 0 or v == 0:
            return 0.0
        try:
            return n ** (v ** -0.172)
        except (OverflowError, ZeroDivisionError, ValueError):
            return 0.0

    def _ai_overuse_ratio(self, counts: Counter, words: List[str]) -> float:
        """
        Calculate ratio of AI-overused words in text.
        AI models show characteristic overuse of certain words.
        """
        if not words:
            return 0.0
        ai_count = sum(counts.get(w, 0) for w in AI_OVERUSED_WORDS)
        return ai_count / len(words)

    def _sophisticated_word_ratio(
        self, content_counts: Counter, content_words: List[str]
    ) -> float:
        """
        Ratio of "sophisticated" (uncommon) words.
        AI uses sophisticated vocabulary unnaturally uniformly.
        """
        if not content_words:
            return 0.0
        soph_count = sum(content_counts.get(w, 0) for w in SOPHISTICATED_WORDS)
        return soph_count / len(content_words)

    def _phrase_repetition(self, words: List[str], n: int = 3) -> float:
        """
        Measure phrase-level repetition using n-gram overlap.
        AI text often repeats structural patterns (phrases, transitions).
        Returns 0.0 (no repetition) to 1.0 (high repetition).
        """
        if len(words) < n * 2:
            return 0.0

        # Build trigrams
        ngrams = [tuple(words[i:i+n]) for i in range(len(words) - n + 1)]
        if not ngrams:
            return 0.0
        ngram_counts = Counter(ngrams)
        repeated = sum(1 for c in ngram_counts.values() if c > 1)
        return repeated / len(ngram_counts) if ngram_counts else 0.0

    def _lexical_density(self, all_words: List[str], content_words: List[str]) -> float:
        """
        Lexical density: content words / all words.
        Higher density → more information-dense text.
        """
        if not all_words:
            return 0.0
        return len(content_words) / len(all_words)

    def _find_ai_overused(self, counts: Counter) -> List[str]:
        """Return list of AI-overused words found in text, sorted by frequency."""
        found = [(w, counts[w]) for w in AI_OVERUSED_WORDS if w in counts]
        found.sort(key=lambda x: x[1], reverse=True)
        return [f"{w}({c})" for w, c in found[:10]]  # Top 10

    # ─────────────────────────────────────────────────────────────────────────
    # AI Probability Computation
    # ─────────────────────────────────────────────────────────────────────────

    def _compute_ai_probability(
        self,
        ttr: float,
        mattr: float,
        hapax: float,
        yule_k: float,
        ai_word_ratio: float,
        repetition: float,
        content_words: List[str]
    ) -> float:
        """
        Compute AI probability from vocabulary metrics.
        """
        signals = []
        weights = []

        # MATTR: AI text typically 0.60-0.75 (moderate, consistent)
        # Human text: wider range, often > 0.75 or < 0.55
        if mattr > 0:
            # AI probability peaks at MATTR ~0.65
            mattr_dist = abs(mattr - 0.65)
            if mattr_dist < 0.10:
                mattr_ai = 0.75  # In AI's "comfort zone"
            elif mattr > 0.80:
                mattr_ai = 0.25  # Very rich vocabulary, likely human
            elif mattr < 0.50:
                mattr_ai = 0.20  # Low vocabulary, could be human informal
            else:
                mattr_ai = 0.50
            signals.append(mattr_ai)
            weights.append(0.25)

        # Hapax ratio: AI tends 0.45-0.60, humans often higher
        if hapax > 0.72:
            hapax_ai = 0.15  # Many unique words = likely human
        elif hapax > 0.60:
            hapax_ai = 0.35
        elif hapax > 0.50:
            hapax_ai = 0.55
        elif hapax > 0.40:
            hapax_ai = 0.65
        else:
            hapax_ai = 0.75  # Low uniqueness = likely AI
        signals.append(hapax_ai)
        weights.append(0.25)

        # AI word overuse ratio
        if ai_word_ratio > 0.08:
            signals.append(0.85)
            weights.append(0.30)
        elif ai_word_ratio > 0.05:
            signals.append(0.65)
            weights.append(0.25)
        elif ai_word_ratio > 0.02:
            signals.append(0.45)
            weights.append(0.20)
        else:
            signals.append(0.20)
            weights.append(0.15)

        # Phrase repetition: higher = more AI-like
        rep_ai = clamp(repetition * 3.0, 0.0, 1.0)
        signals.append(rep_ai)
        weights.append(0.20)

        if not signals:
            return 0.5

        total_weight = sum(weights)
        score = sum(s * w for s, w in zip(signals, weights)) / total_weight
        return clamp(score, 0.0, 1.0)

    def _insufficient_text(self) -> Dict:
        return {
            "ai_probability": 0.5,
            "type_token_ratio": 0.0,
            "mattr": 0.0,
            "hapax_legomena_ratio": 0.0,
            "yule_k": 0.0,
            "brunet_w": 0.0,
            "ai_overuse_ratio": 0.0,
            "sophisticated_word_ratio": 0.0,
            "phrase_repetition_score": 0.0,
            "lexical_density": 0.0,
            "total_words": 0,
            "unique_words": 0,
            "ai_overused_words_found": [],
            "error": "insufficient_text"
        }
