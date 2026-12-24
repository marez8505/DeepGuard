"""
DeepGuard Utility Functions
===========================
Shared helper functions used across all DeepGuard modules.
Author: Edward Marez
License: MIT
"""

import os
import re
import math
import json
import hashlib
import time
from typing import Any, Dict, List, Optional, Tuple
from datetime import datetime


# ─────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────

DEEPGUARD_VERSION = "1.0.0"
MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")


# ─────────────────────────────────────────────
# Terminal Output Sanitization
# ─────────────────────────────────────────────

# ANSI escape sequences (CSI, OSC, and two-byte escapes) plus any remaining
# C0 controls except tab/newline and C1 controls. These can carry OSC/CSI
# sequences used to spoof terminal output when untrusted metadata is printed.
_ANSI_ESCAPE_RE = re.compile(
    r"\x1b\[[0-?]*[ -/]*[@-~]"            # CSI sequences
    r"|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)"  # OSC strings (BEL or ST terminated)
    r"|\x1b[@-Z\\-_]"                      # two-byte escapes
)
_TERMINAL_CONTROL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def sanitize_terminal(text: Any) -> str:
    """Strip terminal escape and control sequences from untrusted text.

    Removes ANSI CSI/OSC/two-byte escape sequences and remaining C0/C1 controls
    so values read from scanned files cannot spoof the terminal. Printable text,
    tabs, and newlines are preserved.
    """
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    text = _ANSI_ESCAPE_RE.sub("", text)
    return _TERMINAL_CONTROL_RE.sub("", text)


# ─────────────────────────────────────────────
# Text Utilities
# ─────────────────────────────────────────────

def tokenize_sentences(text: str) -> List[str]:
    """Split text into sentences using heuristics."""
    # Handle abbreviations and edge cases
    text = re.sub(r'([.!?])\s+([A-Z])', r'\1\n\2', text)
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    return [s.strip() for s in sentences if s.strip() and len(s.strip()) > 3]


def tokenize_words(text: str) -> List[str]:
    """Split text into word tokens (lowercase, alpha only)."""
    return re.findall(r"\b[a-zA-Z']+\b", text.lower())


def tokenize_words_raw(text: str) -> List[str]:
    """Split text into word tokens preserving case."""
    return re.findall(r"\b[a-zA-Z']+\b", text)


def tokenize_paragraphs(text: str) -> List[str]:
    """Split text into paragraphs."""
    paragraphs = re.split(r'\n\s*\n', text.strip())
    return [p.strip() for p in paragraphs if p.strip() and len(p.strip()) > 10]


def extract_sentences_from_paragraph(paragraph: str) -> List[str]:
    """Extract sentences from a single paragraph."""
    return tokenize_sentences(paragraph)


def count_syllables(word: str) -> int:
    """Estimate syllable count for a word."""
    word = word.lower().strip(".,!?;:")
    if len(word) <= 3:
        return 1
    count = 0
    vowels = "aeiouAEIOU"
    prev_vowel = False
    for char in word:
        is_vowel = char in vowels
        if is_vowel and not prev_vowel:
            count += 1
        prev_vowel = is_vowel
    # Adjust for silent e
    if word.endswith('e') and count > 1:
        count -= 1
    return max(1, count)


# ─────────────────────────────────────────────
# Statistical Utilities
# ─────────────────────────────────────────────

def mean(values: List[float]) -> float:
    """Calculate arithmetic mean."""
    if not values:
        return 0.0
    return sum(values) / len(values)


def variance(values: List[float]) -> float:
    """Calculate population variance."""
    if len(values) < 2:
        return 0.0
    m = mean(values)
    return sum((x - m) ** 2 for x in values) / len(values)


def std_dev(values: List[float]) -> float:
    """Calculate population standard deviation."""
    return math.sqrt(variance(values))


def coefficient_of_variation(values: List[float]) -> float:
    """Calculate coefficient of variation (std/mean)."""
    m = mean(values)
    if m == 0:
        return 0.0
    return std_dev(values) / m


def entropy(probabilities: List[float]) -> float:
    """Calculate Shannon entropy from probability distribution."""
    return -sum(p * math.log2(p) for p in probabilities if p > 0)


def normalized_entropy(probabilities: List[float]) -> float:
    """Calculate normalized Shannon entropy (0-1)."""
    n = len(probabilities)
    if n <= 1:
        return 0.0
    max_entropy = math.log2(n)
    if max_entropy == 0:
        return 0.0
    return entropy(probabilities) / max_entropy


def percentile(values: List[float], pct: float) -> float:
    """Calculate percentile of a list of values."""
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    idx = (pct / 100) * (len(sorted_vals) - 1)
    lower = int(idx)
    upper = min(lower + 1, len(sorted_vals) - 1)
    frac = idx - lower
    return sorted_vals[lower] * (1 - frac) + sorted_vals[upper] * frac


def normalize_score(value: float, min_val: float, max_val: float) -> float:
    """Normalize a value to 0-1 range."""
    if max_val == max_val:  # Check not NaN
        if max_val - min_val == 0:
            return 0.5
        return max(0.0, min(1.0, (value - min_val) / (max_val - min_val)))
    return 0.5


def clamp(value: float, min_val: float = 0.0, max_val: float = 100.0) -> float:
    """Clamp a value to [min_val, max_val]."""
    return max(min_val, min(max_val, value))


def weighted_average(values: List[float], weights: List[float]) -> float:
    """Calculate weighted average."""
    if not values or not weights:
        return 0.0
    total_weight = sum(weights)
    if total_weight == 0:
        return 0.0
    return sum(v * w for v, w in zip(values, weights)) / total_weight


# ─────────────────────────────────────────────
# Math Utilities
# ─────────────────────────────────────────────

def log2_safe(x: float) -> float:
    """Safe log2 that handles zero."""
    if x <= 0:
        return -1000.0
    return math.log2(x)


def log_safe(x: float) -> float:
    """Safe natural log that handles zero."""
    if x <= 0:
        return -1000.0
    return math.log(x)


def sigmoid(x: float) -> float:
    """Sigmoid function mapping any real to (0,1)."""
    return 1.0 / (1.0 + math.exp(-x))


def simple_fft(signal: List[float]) -> List[complex]:
    """
    Pure-Python Cooley-Tukey FFT implementation.
    Input length must be a power of 2. If not, zero-pads.
    """
    n = len(signal)
    # Pad to next power of 2
    power = 1
    while power < n:
        power <<= 1
    padded = list(signal) + [0.0] * (power - n)
    return _fft_recursive([complex(x, 0) for x in padded])


def _fft_recursive(x: List[complex]) -> List[complex]:
    """Recursive Cooley-Tukey FFT."""
    n = len(x)
    if n <= 1:
        return x
    even = _fft_recursive(x[::2])
    odd = _fft_recursive(x[1::2])
    t = [complex(math.cos(-2 * math.pi * k / n), math.sin(-2 * math.pi * k / n)) * odd[k % (n // 2)]
         for k in range(n // 2)]
    return [even[k] + t[k] for k in range(n // 2)] + [even[k] - t[k] for k in range(n // 2)]


def magnitude_spectrum(fft_result: List[complex]) -> List[float]:
    """Get magnitude spectrum from FFT result."""
    return [abs(c) for c in fft_result[:len(fft_result) // 2]]


# ─────────────────────────────────────────────
# File Utilities
# ─────────────────────────────────────────────

def load_model(filename: str) -> Dict:
    """Load a model JSON file from the models directory."""
    path = os.path.join(MODELS_DIR, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model file not found: {path}")
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def file_hash(filepath: str) -> str:
    """Calculate SHA-256 hash of a file."""
    sha256 = hashlib.sha256()
    with open(filepath, 'rb') as f:
        for chunk in iter(lambda: f.read(65536), b''):
            sha256.update(chunk)
    return sha256.hexdigest()


def text_hash(text: str) -> str:
    """Calculate SHA-256 hash of text."""
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def read_text_file(filepath: str) -> str:
    """Read a text file, handling common encodings."""
    for encoding in ['utf-8', 'utf-8-sig', 'latin-1', 'cp1252']:
        try:
            with open(filepath, 'r', encoding=encoding) as f:
                return f.read()
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Cannot decode text file: {filepath}")


def parse_eml(filepath: str) -> Dict[str, Any]:
    """Parse a .eml email file into headers and body."""
    content = read_text_file(filepath)
    lines = content.split('\n')
    headers = {}
    body_lines = []
    in_body = False

    for line in lines:
        if not in_body:
            if line.strip() == '':
                in_body = True
            else:
                if ': ' in line:
                    key, _, value = line.partition(': ')
                    headers[key.strip()] = value.strip()
        else:
            body_lines.append(line)

    return {
        'headers': headers,
        'body': '\n'.join(body_lines).strip(),
        'raw': content
    }


# ─────────────────────────────────────────────
# Result Formatting
# ─────────────────────────────────────────────

def format_score(score: float) -> str:
    """Format a 0-100 risk score with label."""
    score = clamp(score)
    if score <= 25:
        label = "Likely Authentic"
    elif score <= 50:
        label = "Low Risk"
    elif score <= 75:
        label = "Suspicious"
    else:
        label = "High Risk"
    return f"{score:.1f}/100 — {label}"


def get_risk_level(score: float) -> str:
    """Get risk level string from score."""
    score = clamp(score)
    if score <= 25:
        return "authentic"
    elif score <= 50:
        return "low_risk"
    elif score <= 75:
        return "suspicious"
    else:
        return "high_risk"


def get_risk_label(score: float) -> str:
    """Get human-readable risk label from score."""
    score = clamp(score)
    if score <= 25:
        return "Likely Authentic"
    elif score <= 50:
        return "Low Risk"
    elif score <= 75:
        return "Suspicious"
    else:
        return "High Risk"


def make_analysis_result(
    detector: str,
    score: float,
    confidence: float,
    findings: List[Dict],
    metadata: Optional[Dict] = None
) -> Dict:
    """Create a standardized analysis result dictionary."""
    return {
        "detector": detector,
        "score": round(clamp(score), 2),
        "confidence": round(clamp(confidence), 2),
        "risk_level": get_risk_level(score),
        "risk_label": get_risk_label(score),
        "findings": findings,
        "metadata": metadata or {},
        "timestamp": datetime.now().isoformat(),
        "deepguard_version": DEEPGUARD_VERSION
    }


def make_finding(
    category: str,
    description: str,
    severity: str,
    evidence: Optional[str] = None,
    score_contribution: float = 0.0
) -> Dict:
    """Create a standardized finding dictionary."""
    assert severity in ("info", "low", "medium", "high", "critical")
    return {
        "category": category,
        "description": description,
        "severity": severity,
        "evidence": evidence or "",
        "score_contribution": round(score_contribution, 2)
    }


# ─────────────────────────────────────────────
# Timing Utilities
# ─────────────────────────────────────────────

class Timer:
    """Simple elapsed-time timer."""
    def __init__(self):
        self.start_time = time.time()

    def elapsed(self) -> float:
        return time.time() - self.start_time

    def elapsed_ms(self) -> float:
        return self.elapsed() * 1000

    def __str__(self):
        elapsed = self.elapsed()
        if elapsed < 1:
            return f"{elapsed * 1000:.1f}ms"
        return f"{elapsed:.2f}s"
