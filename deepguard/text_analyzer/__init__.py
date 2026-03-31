"""
DeepGuard Text Analyzer
========================
LLM-generated text detection using statistical analysis.
"""

from deepguard.text_analyzer.llm_detector import LLMDetector
from deepguard.text_analyzer.phishing_detector import PhishingDetector
from deepguard.text_analyzer.burstiness_analyzer import BurstinessAnalyzer
from deepguard.text_analyzer.vocabulary_analyzer import VocabularyAnalyzer
from deepguard.text_analyzer.perplexity_estimator import PerplexityEstimator

__all__ = [
    "LLMDetector",
    "PhishingDetector",
    "BurstinessAnalyzer",
    "VocabularyAnalyzer",
    "PerplexityEstimator"
]
