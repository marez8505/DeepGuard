"""
Report Generator
================
Generates HTML and JSON forensic reports from DeepGuard analysis results.

Reports include:
- Risk score visualization
- Evidence breakdown with severity indicators
- Sub-detector analysis details
- Technical forensics data
- Recommendations and remediation steps

Author: Edward Marez
License: MIT
"""

import os
import json
from datetime import datetime
from typing import Dict, List, Optional
from deepguard.utils import DEEPGUARD_VERSION, get_risk_label, clamp


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>DeepGuard Forensic Report — {{ title }}</title>
<style>
  :root {
    --bg: #0d1117; --surface: #161b22; --border: #30363d;
    --text: #e6edf3; --muted: #8b949e; --accent: #58a6ff;
    --critical: #f85149; --high: #ff7b72; --medium: #d29922;
    --low: #3fb950; --info: #58a6ff;
    --risk-high: #f85149; --risk-suspicious: #d29922;
    --risk-low: #3fb950; --risk-authentic: #3fb950;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: var(--bg); color: var(--text); font-family: 'Segoe UI', system-ui, sans-serif;
         font-size: 14px; line-height: 1.6; }
  .container { max-width: 960px; margin: 0 auto; padding: 24px 16px; }
  .header { border-bottom: 1px solid var(--border); padding-bottom: 24px; margin-bottom: 32px; }
  .header h1 { font-size: 24px; color: var(--text); display: flex; align-items: center; gap: 12px; }
  .logo { color: var(--accent); font-weight: 800; letter-spacing: -0.5px; }
  .badge { display: inline-block; padding: 2px 10px; border-radius: 12px; font-size: 12px;
           font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em; }
  .badge-critical { background: rgba(248,81,73,0.15); color: var(--critical); border: 1px solid rgba(248,81,73,0.3); }
  .badge-high { background: rgba(255,123,114,0.15); color: var(--high); border: 1px solid rgba(255,123,114,0.3); }
  .badge-medium { background: rgba(210,153,34,0.15); color: var(--medium); border: 1px solid rgba(210,153,34,0.3); }
  .badge-low { background: rgba(63,185,80,0.15); color: var(--low); border: 1px solid rgba(63,185,80,0.3); }
  .badge-info { background: rgba(88,166,255,0.15); color: var(--info); border: 1px solid rgba(88,166,255,0.3); }
  .card { background: var(--surface); border: 1px solid var(--border); border-radius: 8px;
          padding: 20px; margin-bottom: 20px; }
  .card h2 { font-size: 16px; font-weight: 600; color: var(--text); margin-bottom: 16px;
             padding-bottom: 10px; border-bottom: 1px solid var(--border); }
  .score-ring { display: flex; align-items: center; gap: 32px; }
  .score-circle { width: 120px; height: 120px; border-radius: 50%; display: flex; flex-direction: column;
                  align-items: center; justify-content: center; border: 4px solid {{ score_color }};
                  background: rgba(0,0,0,0.2); flex-shrink: 0; }
  .score-number { font-size: 32px; font-weight: 800; color: {{ score_color }}; line-height: 1; }
  .score-label { font-size: 10px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; }
  .score-details { flex: 1; }
  .score-details h3 { font-size: 18px; font-weight: 700; color: {{ score_color }}; margin-bottom: 4px; }
  .score-details p { color: var(--muted); font-size: 13px; }
  .progress-bar { height: 6px; background: var(--border); border-radius: 3px; overflow: hidden; margin: 8px 0; }
  .progress-fill { height: 100%; border-radius: 3px; background: {{ score_color }}; width: {{ score }}%; }
  .meta-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-top: 16px; }
  .meta-item { display: flex; flex-direction: column; gap: 2px; }
  .meta-label { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; }
  .meta-value { font-size: 14px; color: var(--text); font-weight: 500; }
  .findings-list { display: flex; flex-direction: column; gap: 10px; }
  .finding-item { background: rgba(0,0,0,0.2); border-radius: 6px; padding: 12px 16px;
                  border-left: 3px solid; }
  .finding-item.critical { border-color: var(--critical); }
  .finding-item.high { border-color: var(--high); }
  .finding-item.medium { border-color: var(--medium); }
  .finding-item.low { border-color: var(--low); }
  .finding-item.info { border-color: var(--info); }
  .finding-category { font-size: 11px; color: var(--muted); text-transform: uppercase;
                      letter-spacing: 0.05em; margin-bottom: 4px; }
  .finding-desc { font-size: 13px; color: var(--text); font-weight: 500; }
  .finding-evidence { font-size: 12px; color: var(--muted); margin-top: 4px; font-family: monospace;
                      word-break: break-all; }
  .sub-scores { display: grid; grid-template-columns: repeat(auto-fill, minmax(180px, 1fr)); gap: 12px; }
  .sub-score-item { background: rgba(0,0,0,0.2); border-radius: 6px; padding: 12px; }
  .sub-score-name { font-size: 12px; color: var(--muted); margin-bottom: 6px; }
  .sub-score-value { font-size: 20px; font-weight: 700; color: var(--text); }
  .sub-score-bar { height: 4px; background: var(--border); border-radius: 2px; margin-top: 6px; overflow: hidden; }
  .sub-score-fill { height: 100%; border-radius: 2px; }
  .recommendations { list-style: none; }
  .recommendations li { padding: 8px 12px; margin-bottom: 6px; background: rgba(0,0,0,0.2);
                        border-radius: 6px; font-size: 13px; color: var(--text);
                        display: flex; align-items: flex-start; gap: 8px; }
  .rec-icon { color: var(--accent); flex-shrink: 0; }
  .json-block { background: #0d1117; border: 1px solid var(--border); border-radius: 6px;
                padding: 16px; font-family: 'Courier New', monospace; font-size: 12px;
                color: #79c0ff; overflow-x: auto; white-space: pre; max-height: 400px; overflow-y: auto; }
  .footer { text-align: center; color: var(--muted); font-size: 12px;
            padding-top: 24px; border-top: 1px solid var(--border); margin-top: 32px; }
  table { width: 100%; border-collapse: collapse; }
  th { text-align: left; font-size: 11px; color: var(--muted); text-transform: uppercase;
       letter-spacing: 0.05em; padding: 6px 12px; border-bottom: 1px solid var(--border); }
  td { padding: 8px 12px; border-bottom: 1px solid rgba(48,54,61,0.5); font-size: 13px; }
  tr:last-child td { border-bottom: none; }
  @media (max-width: 600px) {
    .meta-grid { grid-template-columns: 1fr; }
    .score-ring { flex-direction: column; text-align: center; }
    .sub-scores { grid-template-columns: 1fr 1fr; }
  }
</style>
</head>
<body>
<div class="container">
  <!-- Header -->
  <div class="header">
    <h1>
      <span class="logo">⬡ DeepGuard</span>
      <span style="color:var(--muted);font-weight:400;font-size:18px;">Forensic Report</span>
    </h1>
    <div style="color:var(--muted);font-size:13px;margin-top:8px;">
      Generated {{ timestamp }} &nbsp;·&nbsp; DeepGuard v{{ version }} &nbsp;·&nbsp;
      <span style="color:var(--accent)">{{ context }}</span>
    </div>
  </div>

  <!-- Risk Score Card -->
  <div class="card">
    <h2>Risk Assessment</h2>
    <div class="score-ring">
      <div class="score-circle">
        <div class="score-number">{{ score }}</div>
        <div class="score-label">/ 100</div>
      </div>
      <div class="score-details">
        <h3>{{ risk_label }}</h3>
        <p>{{ confidence_explanation }}</p>
        <div class="progress-bar"><div class="progress-fill"></div></div>
        <div class="meta-grid">
          <div class="meta-item">
            <span class="meta-label">Confidence</span>
            <span class="meta-value">{{ confidence }}%</span>
          </div>
          <div class="meta-item">
            <span class="meta-label">Risk Level</span>
            <span class="meta-value">{{ risk_label }}</span>
          </div>
          <div class="meta-item">
            <span class="meta-label">Findings</span>
            <span class="meta-value">{{ total_findings }} indicators</span>
          </div>
          <div class="meta-item">
            <span class="meta-label">Source</span>
            <span class="meta-value">{{ source }}</span>
          </div>
        </div>
      </div>
    </div>
  </div>

  <!-- Sub-Scores -->
  {% if sub_scores %}
  <div class="card">
    <h2>Detection Module Scores</h2>
    <div class="sub-scores">
      {% for name, value in sub_scores.items() %}
      <div class="sub-score-item">
        <div class="sub-score-name">{{ name }}</div>
        <div class="sub-score-value">{{ value }}</div>
        <div class="sub-score-bar">
          <div class="sub-score-fill" style="width:{{ value }}%;background:{{ bar_color(value) }}"></div>
        </div>
      </div>
      {% endfor %}
    </div>
  </div>
  {% endif %}

  <!-- Key Findings -->
  <div class="card">
    <h2>Evidence & Findings</h2>
    {% if findings %}
    <div class="findings-list">
      {% for finding in findings %}
      <div class="finding-item {{ finding.severity }}">
        <div class="finding-category">
          <span class="badge badge-{{ finding.severity }}">{{ finding.severity }}</span>
          &nbsp; {{ finding.category }}
        </div>
        <div class="finding-desc">{{ finding.description }}</div>
        {% if finding.evidence %}
        <div class="finding-evidence">{{ finding.evidence }}</div>
        {% endif %}
      </div>
      {% endfor %}
    </div>
    {% else %}
    <p style="color:var(--muted)">No significant findings detected.</p>
    {% endif %}
  </div>

  <!-- Recommendations -->
  <div class="card">
    <h2>Recommendations</h2>
    <ul class="recommendations">
      {% for rec in recommendations %}
      <li><span class="rec-icon">›</span> {{ rec }}</li>
      {% endfor %}
    </ul>
  </div>

  <!-- Raw Data -->
  <div class="card">
    <h2>Technical Data (JSON)</h2>
    <div class="json-block">{{ raw_json }}</div>
  </div>

  <div class="footer">
    DeepGuard v{{ version }} &nbsp;·&nbsp; Author: Edward Marez &nbsp;·&nbsp; MIT License<br>
    <small>This report is for informational purposes. DeepGuard uses statistical methods and may produce false positives/negatives.</small>
  </div>
</div>
</body>
</html>"""


class ReportGenerator:
    """
    Generates HTML and JSON forensic reports from analysis results.

    Supports:
    - HTML: Full styled forensic report
    - JSON: Machine-readable analysis data
    """

    def generate_html(
        self,
        risk_result: Dict,
        analysis_details: Optional[Dict] = None,
        output_path: Optional[str] = None,
        source_label: str = "unknown"
    ) -> str:
        """
        Generate a formatted HTML forensic report.

        Args:
            risk_result: Risk scoring result from RiskScorer
            analysis_details: Optional detailed sub-analyzer results
            output_path: Optional file path to write HTML to
            source_label: Human-readable label for the analyzed content

        Returns:
            HTML string
        """
        score = risk_result.get("risk_score", 50.0)
        risk_label = risk_result.get("risk_label", "Unknown")
        confidence = risk_result.get("confidence", 0.0)
        context = risk_result.get("context", "general")
        findings = risk_result.get("all_findings", risk_result.get("key_evidence", []))
        recommendations = risk_result.get("recommendations", [])
        confidence_explanation = risk_result.get("confidence_explanation", "")
        total_findings = risk_result.get("total_findings", len(findings))

        # Determine score color
        score_color = self._score_to_color(score)

        # Extract sub-scores if available
        sub_scores = {}
        for detector in risk_result.get("detector_breakdown", []):
            name = detector.get("detector", "").replace("Detector", "").replace("Analyzer", "")
            sub_scores[name] = detector.get("score", 0)

        # Add sub-scores from analysis details if available
        if analysis_details:
            meta_sub = analysis_details.get("sub_scores", {})
            for k, v in meta_sub.items():
                name = k.replace("_", " ").title()
                sub_scores[name] = round(v, 1)

        # Prepare JSON data
        combined_data = {
            "risk_assessment": risk_result,
            "analysis_details": analysis_details or {}
        }
        raw_json = json.dumps(combined_data, indent=2, default=str)

        # Build HTML using string substitution (no Jinja2 dependency for basic report)
        html = self._render_template(
            score=round(score, 1),
            risk_label=risk_label,
            confidence=round(confidence, 1),
            score_color=score_color,
            context=context.title(),
            findings=findings,
            sub_scores=sub_scores,
            recommendations=recommendations,
            confidence_explanation=confidence_explanation,
            total_findings=total_findings,
            source=source_label[:60],
            raw_json=raw_json,
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S UTC"),
            version=DEEPGUARD_VERSION
        )

        if output_path:
            os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(html)

        return html

    def generate_json(
        self,
        risk_result: Dict,
        analysis_details: Optional[Dict] = None,
        output_path: Optional[str] = None
    ) -> Dict:
        """
        Generate a machine-readable JSON forensic report.

        Returns combined dict and optionally writes to file.
        """
        report = {
            "deepguard_version": DEEPGUARD_VERSION,
            "report_timestamp": datetime.now().isoformat(),
            "risk_assessment": risk_result,
            "analysis_details": analysis_details or {}
        }

        if output_path:
            os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(report, f, indent=2, default=str)

        return report

    def _score_to_color(self, score: float) -> str:
        """Convert risk score to CSS color."""
        if score >= 76:
            return "#f85149"   # Red
        elif score >= 51:
            return "#d29922"   # Yellow/orange
        elif score >= 26:
            return "#3fb950"   # Green-ish
        else:
            return "#3fb950"   # Green

    def _render_template(self, **kwargs) -> str:
        """Render the HTML template with provided context values."""
        findings = kwargs.pop("findings", [])
        sub_scores = kwargs.pop("sub_scores", {})
        recommendations = kwargs.pop("recommendations", [])
        score_color = kwargs["score_color"]

        # Build findings HTML
        findings_html = self._render_findings(findings)
        sub_scores_html = self._render_sub_scores(sub_scores, score_color)
        recommendations_html = self._render_recommendations(recommendations)

        html = HTML_TEMPLATE

        # Remove Jinja2-style conditionals and loops — replace with rendered HTML
        html = html.replace(
            """  {% if sub_scores %}
  <div class="card">
    <h2>Detection Module Scores</h2>
    <div class="sub-scores">
      {% for name, value in sub_scores.items() %}
      <div class="sub-score-item">
        <div class="sub-score-name">{{ name }}</div>
        <div class="sub-score-value">{{ value }}</div>
        <div class="sub-score-bar">
          <div class="sub-score-fill" style="width:{{ value }}%;background:{{ bar_color(value) }}"></div>
        </div>
      </div>
      {% endfor %}
    </div>
  </div>
  {% endif %}""",
            sub_scores_html
        )

        html = html.replace(
            """    {% if findings %}
    <div class="findings-list">
      {% for finding in findings %}
      <div class="finding-item {{ finding.severity }}">
        <div class="finding-category">
          <span class="badge badge-{{ finding.severity }}">{{ finding.severity }}</span>
          &nbsp; {{ finding.category }}
        </div>
        <div class="finding-desc">{{ finding.description }}</div>
        {% if finding.evidence %}
        <div class="finding-evidence">{{ finding.evidence }}</div>
        {% endif %}
      </div>
      {% endfor %}
    </div>
    {% else %}
    <p style="color:var(--muted)">No significant findings detected.</p>
    {% endif %}""",
            findings_html
        )

        html = html.replace(
            """      {% for rec in recommendations %}
      <li><span class="rec-icon">›</span> {{ rec }}</li>
      {% endfor %}""",
            recommendations_html
        )

        # Simple value substitutions
        for key, value in kwargs.items():
            html = html.replace("{{ " + key + " }}", str(value))

        return html

    def _render_findings(self, findings: List[Dict]) -> str:
        if not findings:
            return '<p style="color:var(--muted)">No significant findings detected.</p>'
        parts = ['<div class="findings-list">']
        for f in findings:
            sev = f.get("severity", "info")
            cat = f.get("category", "").replace("_", " ").title()
            desc = f.get("description", "")
            evidence = f.get("evidence", "")
            evidence_html = f'<div class="finding-evidence">{self._escape(evidence)}</div>' if evidence else ""
            parts.append(f'''
      <div class="finding-item {sev}">
        <div class="finding-category">
          <span class="badge badge-{sev}">{sev}</span>&nbsp;{self._escape(cat)}
        </div>
        <div class="finding-desc">{self._escape(desc)}</div>
        {evidence_html}
      </div>''')
        parts.append('</div>')
        return '\n'.join(parts)

    def _render_sub_scores(self, sub_scores: Dict, score_color: str) -> str:
        if not sub_scores:
            return ""
        parts = ['<div class="card"><h2>Detection Module Scores</h2><div class="sub-scores">']
        for name, value in sub_scores.items():
            color = self._score_to_color(float(value))
            parts.append(f'''
        <div class="sub-score-item">
          <div class="sub-score-name">{self._escape(str(name))}</div>
          <div class="sub-score-value" style="color:{color}">{value}</div>
          <div class="sub-score-bar">
            <div class="sub-score-fill" style="width:{value}%;background:{color}"></div>
          </div>
        </div>''')
        parts.append('</div></div>')
        return '\n'.join(parts)

    def _render_recommendations(self, recommendations: List[str]) -> str:
        parts = []
        for rec in recommendations:
            rec_clean = rec.replace("⚠ ", "").strip()
            parts.append(f'<li><span class="rec-icon">›</span> {self._escape(rec_clean)}</li>')
        return '\n'.join(parts)

    def _escape(self, text: str) -> str:
        """Basic HTML escaping."""
        return (str(text)
                .replace("&", "&amp;")
                .replace("<", "&lt;")
                .replace(">", "&gt;")
                .replace('"', "&quot;"))
