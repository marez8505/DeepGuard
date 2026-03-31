"""
AI Phishing Detector
====================
Detects AI-crafted phishing content using pattern recognition
and linguistic analysis specific to LLM-generated social engineering.

The "AI Phishing Signature": LLMs produce phishing emails with:
1. Unnaturally perfect grammar combined with high-urgency framing
2. Corporate-tone mimicry that's too polished (AI-crafted brand voice)
3. Characteristic transition phrases and hedging + urgency patterns
4. Templated personalization with smooth AI-polished body text
5. Over-formality that contrasts with the urgency being expressed

Stats (2025-2026): AI-generated phishing achieves 72% open rates vs 36%
for traditional phishing — the polish removes the "tells" humans learned
to spot in older phishing attempts.

Author: Edward Marez
License: MIT
"""

import re
from typing import Dict, List, Tuple, Optional
from deepguard.utils import (
    load_model, tokenize_sentences, tokenize_words,
    tokenize_paragraphs, mean, clamp, make_finding
)


class PhishingDetector:
    """
    Detects AI-generated phishing content.

    Analyzes text for:
    - Urgency patterns (especially AI-styled urgency)
    - Brand impersonation
    - Credential harvesting language
    - AI linguistic markers (hedging + urgency combo)
    - Suspicious URL patterns
    - Grammar/formality vs urgency mismatch
    """

    def __init__(self):
        self._patterns = self._load_patterns()

    def _load_patterns(self) -> Dict:
        try:
            return load_model("phishing_patterns.json")
        except FileNotFoundError:
            return self._fallback_patterns()

    def _fallback_patterns(self) -> Dict:
        return {
            "urgency_phrases": [
                "immediate action required", "account will be suspended",
                "verify your account immediately", "unusual activity detected",
                "expires in 24 hours", "act now to avoid"
            ],
            "brand_impersonation": ["paypal", "amazon", "microsoft", "apple", "google"],
            "credential_harvesting": [
                "enter your password", "confirm your account details",
                "update your payment", "verify your identity"
            ],
            "ai_linguistic_markers": {
                "hedging_with_urgency": ["please be advised that", "we want to inform you"],
                "over_polite": ["thank you for your continued trust", "we value your relationship"],
                "ai_transition_phrases": ["furthermore,", "additionally,", "in conclusion,"],
                "perfect_corporate_tone": [
                    "to ensure the security of your account",
                    "to maintain the integrity of our platform"
                ]
            },
            "suspicious_urls": ["bit.ly", "tinyurl", "login", "signin", "verify"],
            "phishing_score_weights": {
                "urgency_phrase": 8, "brand_impersonation": 12,
                "credential_harvesting": 15, "hedging_with_urgency": 10,
                "over_polite": 5, "ai_transition_phrases": 6,
                "perfect_corporate_tone": 7, "suspicious_url": 10,
                "request_for_action": 8, "threat_of_consequence": 12
            }
        }

    # ─────────────────────────────────────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────────────────────────────────────

    def analyze(self, text: str) -> Dict:
        """
        Full phishing analysis of text content.

        Returns:
            - phishing_score: 0-100 (higher = more likely AI phishing)
            - ai_crafted_probability: 0.0-1.0
            - is_phishing: bool
            - is_ai_crafted: bool
            - findings: list of findings
            - pattern_matches: detailed match breakdown
        """
        text_lower = text.lower()
        findings = []
        pattern_matches = {}
        raw_score = 0.0
        weights = self._patterns.get("phishing_score_weights", {})

        # 1. Urgency pattern detection
        urgency_result = self._check_urgency_patterns(text_lower)
        pattern_matches["urgency"] = urgency_result
        urgency_score = urgency_result["count"] * weights.get("urgency_phrase", 8)
        raw_score += urgency_score
        if urgency_result["count"] > 0:
            findings.append(make_finding(
                "urgency_patterns",
                f"Found {urgency_result['count']} AI-crafted urgency phrase(s)",
                "high" if urgency_result["count"] > 2 else "medium",
                evidence="; ".join(urgency_result["matches"][:3]),
                score_contribution=min(urgency_score, 30)
            ))

        # 2. Brand impersonation
        brand_result = self._check_brand_impersonation(text_lower)
        pattern_matches["brand_impersonation"] = brand_result
        brand_score = len(brand_result["brands_found"]) * weights.get("brand_impersonation", 12)
        raw_score += brand_score
        if brand_result["brands_found"]:
            findings.append(make_finding(
                "brand_impersonation",
                f"Brand impersonation detected: {', '.join(brand_result['brands_found'])}",
                "high",
                evidence=f"Brands referenced: {', '.join(brand_result['brands_found'])}",
                score_contribution=min(brand_score, 25)
            ))

        # 3. Credential harvesting
        cred_result = self._check_credential_harvesting(text_lower)
        pattern_matches["credential_harvesting"] = cred_result
        cred_score = cred_result["count"] * weights.get("credential_harvesting", 15)
        raw_score += cred_score
        if cred_result["count"] > 0:
            findings.append(make_finding(
                "credential_harvesting",
                f"Found {cred_result['count']} credential harvesting phrase(s)",
                "critical",
                evidence="; ".join(cred_result["matches"][:2]),
                score_contribution=min(cred_score, 35)
            ))

        # 4. AI linguistic markers
        ai_marker_result = self._check_ai_markers(text_lower, text)
        pattern_matches["ai_markers"] = ai_marker_result
        ai_score = ai_marker_result["total_score"]
        raw_score += ai_score
        if ai_marker_result["total_score"] > 10:
            findings.append(make_finding(
                "ai_linguistic_markers",
                "AI-characteristic linguistic patterns detected",
                "high" if ai_marker_result["total_score"] > 25 else "medium",
                evidence=ai_marker_result["description"],
                score_contribution=min(ai_score, 30)
            ))

        # 5. Suspicious URLs
        url_result = self._check_suspicious_urls(text)
        pattern_matches["urls"] = url_result
        url_score = url_result["count"] * weights.get("suspicious_url", 10)
        raw_score += url_score
        if url_result["count"] > 0:
            findings.append(make_finding(
                "suspicious_urls",
                f"Found {url_result['count']} suspicious URL pattern(s)",
                "high",
                evidence="; ".join(url_result["urls"][:3]),
                score_contribution=min(url_score, 20)
            ))

        # 6. Grammar-formality vs urgency mismatch
        mismatch_result = self._check_formality_urgency_mismatch(text)
        pattern_matches["formality_urgency_mismatch"] = mismatch_result
        if mismatch_result["is_mismatch"]:
            raw_score += 20
            findings.append(make_finding(
                "ai_formality_mismatch",
                "Unnaturally formal/polished language combined with high urgency — AI phishing signature",
                "high",
                evidence=mismatch_result["description"],
                score_contribution=20
            ))

        # 7. Action demands
        action_result = self._check_action_demands(text_lower)
        pattern_matches["action_demands"] = action_result
        if action_result["count"] > 0:
            action_score = action_result["count"] * weights.get("request_for_action", 8)
            raw_score += action_score
            findings.append(make_finding(
                "action_demands",
                f"Found {action_result['count']} action demand(s)",
                "medium",
                evidence="; ".join(action_result["matches"][:2]),
                score_contribution=min(action_score, 15)
            ))

        # Normalize score to 0-100
        phishing_score = clamp(raw_score, 0.0, 100.0)
        ai_crafted_prob = self._estimate_ai_crafted_probability(
            phishing_score, ai_marker_result, mismatch_result
        )

        return {
            "phishing_score": round(phishing_score, 2),
            "ai_crafted_probability": round(ai_crafted_prob, 4),
            "is_phishing": phishing_score >= 40,
            "is_ai_crafted": ai_crafted_prob >= 0.55,
            "findings": findings,
            "pattern_matches": pattern_matches,
            "text_length": len(text),
            "sentence_count": len(tokenize_sentences(text))
        }

    def score_for_detection(self, text: str) -> float:
        """Return 0–100 phishing AI-crafting score."""
        result = self.analyze(text)
        # Weight both phishing likelihood and AI crafting
        return round(0.4 * result["phishing_score"] + 0.6 * result["ai_crafted_probability"] * 100, 2)

    # ─────────────────────────────────────────────────────────────────────────
    # Pattern Checkers
    # ─────────────────────────────────────────────────────────────────────────

    def _check_urgency_patterns(self, text_lower: str) -> Dict:
        patterns = self._patterns.get("urgency_phrases", [])
        matches = [p for p in patterns if p in text_lower]
        return {"count": len(matches), "matches": matches}

    def _check_brand_impersonation(self, text_lower: str) -> Dict:
        brands = self._patterns.get("brand_impersonation", [])
        found = [b for b in brands if b in text_lower]
        # Check for explicit impersonation signals
        impersonation_signals = [
            "from " + b for b in found
            if "from " + b in text_lower or b + " security" in text_lower
            or b + " support" in text_lower or b + " team" in text_lower
        ]
        return {
            "brands_found": list(set(found)),
            "impersonation_signals": impersonation_signals,
            "count": len(found)
        }

    def _check_credential_harvesting(self, text_lower: str) -> Dict:
        patterns = self._patterns.get("credential_harvesting", [])
        matches = [p for p in patterns if p in text_lower]
        return {"count": len(matches), "matches": matches}

    def _check_ai_markers(self, text_lower: str, text_original: str) -> Dict:
        """Check for AI-specific linguistic patterns."""
        markers = self._patterns.get("ai_linguistic_markers", {})
        weights = self._patterns.get("phishing_score_weights", {})
        total_score = 0.0
        details = []

        hedging = markers.get("hedging_with_urgency", [])
        hedging_matches = [p for p in hedging if p in text_lower]
        if hedging_matches:
            score = len(hedging_matches) * weights.get("hedging_with_urgency", 10)
            total_score += score
            details.append(f"Hedging+urgency: {len(hedging_matches)} match(es)")

        over_polite = markers.get("over_polite", [])
        polite_matches = [p for p in over_polite if p in text_lower]
        if polite_matches:
            score = len(polite_matches) * weights.get("over_polite", 5)
            total_score += score
            details.append(f"Over-polite language: {len(polite_matches)} match(es)")

        transitions = markers.get("ai_transition_phrases", [])
        trans_matches = [p for p in transitions if p in text_lower]
        if trans_matches:
            score = len(trans_matches) * weights.get("ai_transition_phrases", 6)
            total_score += score
            details.append(f"AI transition phrases: {len(trans_matches)} ({', '.join(trans_matches[:3])})")

        corp_tone = markers.get("perfect_corporate_tone", [])
        corp_matches = [p for p in corp_tone if p in text_lower]
        if corp_matches:
            score = len(corp_matches) * weights.get("perfect_corporate_tone", 7)
            total_score += score
            details.append(f"AI corporate tone: {len(corp_matches)} match(es)")

        return {
            "total_score": total_score,
            "hedging_with_urgency": len(hedging_matches),
            "over_polite": len(polite_matches),
            "ai_transitions": len(trans_matches),
            "corporate_tone": len(corp_matches),
            "description": "; ".join(details) if details else "No AI markers detected"
        }

    def _check_suspicious_urls(self, text: str) -> Dict:
        """Find suspicious URL patterns."""
        url_pattern = re.compile(
            r'https?://[^\s<>"{}|\\^`\[\]]+', re.IGNORECASE
        )
        urls = url_pattern.findall(text)
        suspicious_keywords = self._patterns.get("suspicious_urls", [])
        suspicious = []
        for url in urls:
            url_lower = url.lower()
            if any(kw in url_lower for kw in suspicious_keywords):
                suspicious.append(url)
            elif len(re.findall(r'[^a-zA-Z0-9]', url.split('//')[-1].split('/')[0])) > 3:
                suspicious.append(url)  # Suspicious domain (many special chars)

        return {"count": len(suspicious), "urls": suspicious, "total_urls": len(urls)}

    def _check_formality_urgency_mismatch(self, text: str) -> Dict:
        """
        Detect AI phishing signature: formal language + urgent request.
        Real human phishing tends to be either urgent/informal OR formal/non-urgent.
        AI phishing combines high formality WITH high urgency = unnatural combination.
        """
        # Urgency indicators
        urgency_words = {
            "immediately", "urgent", "expires", "suspended", "compromised",
            "detected", "warning", "critical", "emergency", "now", "alert",
            "terminate", "verify now", "act now", "last chance", "final"
        }
        # Formality indicators
        formality_words = {
            "pursuant", "accordance", "herewith", "aforementioned", "therefore",
            "consequently", "furthermore", "sincerely", "regards", "respectfully",
            "appreciated", "valued customer", "we wish to inform", "kindly",
            "please be advised", "please note that", "we would like to"
        }

        text_lower = text.lower()
        words = tokenize_words(text_lower)
        word_set = set(words)

        urgency_count = sum(1 for w in urgency_words if w in text_lower)
        formality_count = sum(1 for w in formality_words if w in text_lower)

        # Mismatch = both high urgency AND high formality
        is_mismatch = urgency_count >= 2 and formality_count >= 2
        mismatch_score = min(urgency_count, 5) * min(formality_count, 5)

        return {
            "is_mismatch": is_mismatch,
            "urgency_count": urgency_count,
            "formality_count": formality_count,
            "mismatch_score": mismatch_score,
            "description": (
                f"High urgency ({urgency_count} indicators) combined with formal language "
                f"({formality_count} indicators) — characteristic AI phishing signature"
            ) if is_mismatch else "No significant formality/urgency mismatch detected"
        }

    def _check_action_demands(self, text_lower: str) -> Dict:
        """Detect explicit action demands."""
        action_patterns = [
            r"click (?:here|this link|below)",
            r"(?:tap|press) (?:here|the link|the button)",
            r"(?:log|sign) in (?:to|at)",
            r"(?:download|open|install) (?:the|this|our)",
            r"(?:call|contact) (?:us|our|the) (?:immediately|now|urgently)",
            r"respond (?:to this|within|immediately)",
            r"(?:do not|don't) ignore",
            r"follow (?:the|this) (?:link|instructions)",
        ]
        matches = []
        for pattern in action_patterns:
            if re.search(pattern, text_lower):
                matches.append(pattern)
        return {"count": len(matches), "matches": matches}

    # ─────────────────────────────────────────────────────────────────────────
    # Scoring
    # ─────────────────────────────────────────────────────────────────────────

    def _estimate_ai_crafted_probability(
        self,
        phishing_score: float,
        ai_marker_result: Dict,
        mismatch_result: Dict
    ) -> float:
        """
        Estimate probability that this phishing content is AI-crafted.
        A phishing email can be human-made; AI crafting is a separate signal.
        """
        if phishing_score < 20:
            return 0.1  # Not even phishing

        # AI marker strength
        ai_marker_score = ai_marker_result.get("total_score", 0.0)
        marker_prob = clamp(ai_marker_score / 50.0, 0.0, 1.0)

        # Formality/urgency mismatch — strong AI indicator
        mismatch_prob = 0.85 if mismatch_result.get("is_mismatch") else 0.20

        # AI transition phrase count
        trans_count = ai_marker_result.get("ai_transitions", 0)
        trans_prob = clamp(0.2 + trans_count * 0.15, 0.0, 0.9)

        # Weighted combination
        combined = (0.40 * marker_prob + 0.40 * mismatch_prob + 0.20 * trans_prob)

        # Scale up with phishing score (if very phishy, AI probability rises)
        scale = 0.6 + 0.4 * (phishing_score / 100.0)
        return clamp(combined * scale, 0.0, 1.0)
