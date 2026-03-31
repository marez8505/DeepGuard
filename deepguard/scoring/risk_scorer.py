"""
Risk Scorer
===========
Unified AI-content risk scoring engine for DeepGuard.

Produces a consistent 0-100 risk score with:
- Evidence-weighted scoring
- Confidence intervals
- Risk level classification
- Actionable recommendations

Risk Scale:
   0-25: Likely Authentic
  26-50: Low Risk (minor indicators)
  51-75: Suspicious (multiple AI indicators)
  76-100: High Risk (strong AI-generation evidence)

Author: Edward Marez
License: MIT
"""

from typing import Dict, List, Optional
from deepguard.utils import clamp, make_finding, get_risk_level, get_risk_label
from deepguard.scoring.confidence_engine import ConfidenceEngine


class RiskScorer:
    """
    Unified risk scoring engine.

    Takes analysis results from any detector and produces
    standardized risk scores with evidence summaries.
    """

    def __init__(self):
        self._confidence_engine = ConfidenceEngine()

    def score(
        self,
        analysis_results: List[Dict],
        context: str = "general"
    ) -> Dict:
        """
        Produce unified risk score from one or more analysis results.

        Args:
            analysis_results: List of result dicts from detectors
            context: "text" | "audio" | "image" | "profile" | "email" | "general"

        Returns:
            Unified risk assessment dict
        """
        if not analysis_results:
            return self._empty_result()

        # Filter valid results
        valid = [r for r in analysis_results if isinstance(r, dict) and "score" in r]
        if not valid:
            return self._empty_result()

        # Combine scores
        combined = self._confidence_engine.combine_scores(valid)

        final_score = clamp(combined["combined_score"])
        confidence = clamp(combined["combined_confidence"], 10, 97)

        # Risk classification
        risk_level = get_risk_level(final_score)
        risk_label = get_risk_label(final_score)

        # Aggregate findings across all results
        all_findings = []
        for r in valid:
            all_findings.extend(r.get("findings", []))

        # Sort by severity
        severity_order = {"critical": 0, "high": 1, "medium": 2, "low": 3, "info": 4}
        all_findings.sort(key=lambda f: severity_order.get(f.get("severity", "info"), 4))

        # Key evidence items (top 5 most severe)
        key_evidence = all_findings[:5]

        # Detector breakdown
        detector_breakdown = [
            {
                "detector": r.get("detector", "unknown"),
                "score": r.get("score", 0),
                "confidence": r.get("confidence", 0),
                "risk_level": r.get("risk_level", "unknown")
            }
            for r in valid
        ]

        # Recommendations
        recommendations = self._get_recommendations(final_score, context, all_findings)

        return {
            "risk_score": round(final_score, 2),
            "risk_level": risk_level,
            "risk_label": risk_label,
            "confidence": round(confidence, 2),
            "confidence_interval": combined.get("confidence_interval", (0, 100)),
            "confidence_explanation": self._confidence_engine.explain_confidence(confidence),
            "detector_breakdown": detector_breakdown,
            "key_evidence": key_evidence,
            "all_findings": all_findings,
            "total_findings": len(all_findings),
            "context": context,
            "recommendations": recommendations
        }

    def score_single(self, analysis_result: Dict, context: str = "general") -> Dict:
        """Score a single analysis result."""
        return self.score([analysis_result], context)

    def _get_recommendations(
        self, score: float, context: str, findings: List[Dict]
    ) -> List[str]:
        """Generate actionable recommendations based on score and context."""
        recommendations = []

        if score >= 76:
            recommendations.append("⚠ HIGH RISK: Strong evidence of AI-generated content detected")
            if context == "email" or context == "text":
                recommendations.append("Do not click any links or provide any credentials")
                recommendations.append("Report to security team immediately")
                recommendations.append("Block sender and mark as phishing")
            elif context == "audio":
                recommendations.append("Verify caller identity through independent channel before acting")
                recommendations.append("Do not wire transfer or share credentials based on this voice")
                recommendations.append("Record and preserve audio as evidence")
            elif context == "image":
                recommendations.append("Do not use this image for identity verification")
                recommendations.append("Reverse image search to find source")
            elif context == "profile":
                recommendations.append("Do not engage with this account or share personal information")
                recommendations.append("Report account to platform as potentially fake")
                recommendations.append("Block account to prevent further contact attempts")

        elif score >= 51:
            recommendations.append("SUSPICIOUS: Multiple AI indicators detected — proceed with caution")
            recommendations.append("Seek additional verification before taking any requested action")
            recommendations.append("Cross-reference with other trusted sources")

        elif score >= 26:
            recommendations.append("LOW RISK: Minor AI indicators present — verify through secondary channel if sensitive")
            recommendations.append("Monitor for additional suspicious behavior")

        else:
            recommendations.append("LOW RISK: Content appears authentic based on available analysis")
            recommendations.append("Standard security practices still apply")

        return recommendations

    def create_summary(self, risk_result: Dict) -> str:
        """Create a text summary of the risk assessment."""
        score = risk_result.get("risk_score", 0)
        label = risk_result.get("risk_label", "Unknown")
        confidence = risk_result.get("confidence", 0)
        total_findings = risk_result.get("total_findings", 0)

        lines = [
            f"DeepGuard Risk Assessment",
            f"{'─' * 40}",
            f"Risk Score:  {score:.1f}/100 — {label}",
            f"Confidence:  {confidence:.1f}%",
            f"Findings:    {total_findings} indicator(s) detected",
            f"",
            "Key Evidence:"
        ]

        for i, finding in enumerate(risk_result.get("key_evidence", [])[:3], 1):
            severity = finding.get("severity", "info").upper()
            desc = finding.get("description", "")
            lines.append(f"  {i}. [{severity}] {desc}")

        if not risk_result.get("key_evidence"):
            lines.append("  No significant indicators found")

        lines.append("")
        lines.append("Recommendations:")
        for rec in risk_result.get("recommendations", [])[:3]:
            lines.append(f"  • {rec}")

        return "\n".join(lines)

    def _empty_result(self) -> Dict:
        return {
            "risk_score": 50.0,
            "risk_level": "low_risk",
            "risk_label": "Low Risk",
            "confidence": 0.0,
            "confidence_interval": (0.0, 100.0),
            "confidence_explanation": "No analysis results provided",
            "detector_breakdown": [],
            "key_evidence": [],
            "all_findings": [],
            "total_findings": 0,
            "context": "general",
            "recommendations": ["Provide content for analysis"]
        }
