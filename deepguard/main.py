"""
DeepGuard CLI
=============
Command-line interface for the DeepGuard AI content detection toolkit.

Commands:
  analyze-text    Analyze text for LLM generation or AI phishing
  analyze-audio   Analyze WAV audio for deepfake/TTS signatures
  analyze-image   Analyze images for GAN/diffusion model artifacts
  analyze-profile Analyze social media profile JSON for synthetic indicators
  scan-email      Full email analysis (text + phishing + attachments)
  report          Generate HTML/JSON forensic report from analysis results
  demo            Run demonstration with sample data

Author: Edward Marez
License: MIT
"""

import os
import sys
import json
import argparse
import textwrap
from datetime import datetime
from typing import Dict, Optional

from deepguard import __version__
from deepguard.utils import read_text_file, parse_eml, sanitize_terminal, Timer


# ─────────────────────────────────────────────────────────────────────────────
# ANSI Colors
# ─────────────────────────────────────────────────────────────────────────────

def _supports_color() -> bool:
    return hasattr(sys.stdout, 'isatty') and sys.stdout.isatty()


class C:
    """ANSI color codes."""
    if _supports_color():
        RESET = "\033[0m"
        BOLD = "\033[1m"
        RED = "\033[91m"
        YELLOW = "\033[93m"
        GREEN = "\033[92m"
        BLUE = "\033[94m"
        CYAN = "\033[96m"
        MAGENTA = "\033[95m"
        DIM = "\033[2m"
    else:
        RESET = BOLD = RED = YELLOW = GREEN = BLUE = CYAN = MAGENTA = DIM = ""


def score_color(score: float) -> str:
    if score >= 76:
        return C.RED
    elif score >= 51:
        return C.YELLOW
    elif score >= 26:
        return C.GREEN
    else:
        return C.GREEN


def print_header():
    print(f"""
{C.CYAN}{C.BOLD}╔══════════════════════════════════════════════════════════╗
║  ⬡  DeepGuard v{__version__:<44}║
║     AI-Generated Content Detection Toolkit              ║
║     Author: Edward Marez  ·  MIT License                ║
╚══════════════════════════════════════════════════════════╝{C.RESET}
""")


def print_result_banner(result: Dict, label: str = ""):
    """Print a formatted result banner."""
    score = result.get("score", result.get("risk_score", 50.0))
    risk_label = result.get("risk_label", "Unknown")
    confidence = result.get("confidence", 0.0)
    col = score_color(score)

    # Risk bar
    bar_len = 40
    filled = int(score / 100 * bar_len)
    bar = f"{col}{'█' * filled}{C.DIM}{'░' * (bar_len - filled)}{C.RESET}"

    print(f"\n{C.BOLD}{'─' * 60}{C.RESET}")
    if label:
        print(f"  {C.DIM}Source:{C.RESET} {label}")
    print(f"  {C.BOLD}Risk Score:{C.RESET} {col}{C.BOLD}{score:.1f}/100{C.RESET} — {col}{C.BOLD}{risk_label}{C.RESET}")
    print(f"  {C.BOLD}Confidence:{C.RESET} {confidence:.1f}%")
    print(f"  [{bar}] {score:.1f}%")
    print(f"{C.BOLD}{'─' * 60}{C.RESET}")


def print_findings(findings: list, max_findings: int = 10):
    """Print findings in formatted output."""
    if not findings:
        print(f"  {C.GREEN}✓ No significant AI indicators detected{C.RESET}")
        return

    severity_icons = {
        "critical": f"{C.RED}●{C.RESET}",
        "high": f"{C.RED}◉{C.RESET}",
        "medium": f"{C.YELLOW}◎{C.RESET}",
        "low": f"{C.GREEN}○{C.RESET}",
        "info": f"{C.BLUE}·{C.RESET}"
    }
    severity_colors = {
        "critical": C.RED,
        "high": C.RED,
        "medium": C.YELLOW,
        "low": C.GREEN,
        "info": C.BLUE
    }

    print(f"\n{C.BOLD}Findings:{C.RESET}")
    for i, finding in enumerate(findings[:max_findings]):
        sev = finding.get("severity", "info")
        icon = severity_icons.get(sev, "·")
        col = severity_colors.get(sev, "")
        cat = finding.get("category", "").replace("_", " ").upper()
        desc = finding.get("description", "")
        evidence = finding.get("evidence", "")

        print(f"  {icon} {col}{C.BOLD}[{sev.upper()}]{C.RESET} {C.DIM}{cat}{C.RESET}")
        # Word wrap description
        wrapped = textwrap.fill(desc, width=70, initial_indent="    ", subsequent_indent="    ")
        print(wrapped)
        if evidence:
            ev_wrapped = textwrap.fill(
                f"Evidence: {evidence}", width=68,
                initial_indent="    → ", subsequent_indent="      "
            )
            print(f"{C.DIM}{ev_wrapped}{C.RESET}")

    if len(findings) > max_findings:
        print(f"  {C.DIM}... and {len(findings) - max_findings} more findings{C.RESET}")


# ─────────────────────────────────────────────────────────────────────────────
# Command: analyze-text
# ─────────────────────────────────────────────────────────────────────────────

def cmd_analyze_text(args):
    """Analyze text for LLM generation or AI phishing."""
    print_header()

    # Load text
    if args.input:
        filepath = args.input
        if not os.path.exists(filepath):
            print(f"{C.RED}Error: File not found: {filepath}{C.RESET}")
            sys.exit(1)
        try:
            if filepath.lower().endswith('.eml'):
                eml = parse_eml(filepath)
                text = eml['body']
                print(f"  {C.DIM}Parsed email: {sanitize_terminal(eml['headers'].get('Subject', 'No subject'))}{C.RESET}")
            else:
                text = read_text_file(filepath)
        except Exception as e:
            print(f"{C.RED}Error reading file: {e}{C.RESET}")
            sys.exit(1)
        label = os.path.basename(filepath)
    elif args.text:
        text = args.text
        label = "stdin"
    else:
        print(f"{C.RED}Error: Provide --input FILE or --text TEXT{C.RESET}")
        sys.exit(1)

    mode = getattr(args, 'mode', 'llm')
    print(f"  Analyzing text ({len(text)} chars, mode={mode})...\n")
    timer = Timer()

    from deepguard.text_analyzer.llm_detector import LLMDetector
    from deepguard.text_analyzer.phishing_detector import PhishingDetector
    from deepguard.scoring.risk_scorer import RiskScorer

    results = []

    # LLM detection
    detector = LLMDetector()
    llm_result = detector.analyze(text)
    results.append(llm_result)

    # Phishing detection
    if mode == 'phishing' or mode == 'all':
        phish = PhishingDetector()
        phish_raw = phish.analyze(text)
        # Convert to standard result format
        from deepguard.utils import make_analysis_result
        phish_result = make_analysis_result(
            detector="PhishingDetector",
            score=phish_raw["phishing_score"],
            confidence=70.0,
            findings=phish_raw.get("findings", []),
            metadata={"phishing_detail": phish_raw}
        )
        results.append(phish_result)

    scorer = RiskScorer()
    risk = scorer.score(results, context="email" if mode == "phishing" else "text")

    print_result_banner(risk, label=label)
    print_findings(risk.get("all_findings", []))

    # Sub-scores
    sub = llm_result.get("metadata", {}).get("sub_scores", {})
    if sub:
        print(f"\n{C.BOLD}Sub-Detector Scores:{C.RESET}")
        for name, val in sub.items():
            col = score_color(val)
            bar = "█" * int(val / 5)
            print(f"  {name:<20} {col}{val:>5.1f}{C.RESET} {C.DIM}{bar}{C.RESET}")

    print(f"\n  {C.DIM}Analysis completed in {timer}{C.RESET}")

    # Save result if requested
    if getattr(args, 'output', None):
        _save_result(risk, llm_result, args.output)

    return risk


# ─────────────────────────────────────────────────────────────────────────────
# Command: analyze-audio
# ─────────────────────────────────────────────────────────────────────────────

def cmd_analyze_audio(args):
    """Analyze WAV audio for deepfake signatures."""
    print_header()

    if not args.input or not os.path.exists(args.input):
        print(f"{C.RED}Error: WAV file not found: {getattr(args, 'input', 'none')}{C.RESET}")
        sys.exit(1)

    print(f"  Analyzing audio: {args.input}...\n")
    timer = Timer()

    from deepguard.audio_analyzer.deepfake_audio import DeepfakeAudioDetector
    from deepguard.scoring.risk_scorer import RiskScorer

    detector = DeepfakeAudioDetector()
    result = detector.analyze_file(args.input)

    scorer = RiskScorer()
    risk = scorer.score_single(result, context="audio")

    print_result_banner(risk, label=sanitize_terminal(os.path.basename(args.input)))
    print_findings(risk.get("all_findings", []))

    sub = result.get("metadata", {}).get("sub_scores", {})
    if sub:
        print(f"\n{C.BOLD}Sub-Detector Scores:{C.RESET}")
        for name, val in sub.items():
            col = score_color(val)
            print(f"  {name:<25} {col}{val:>5.1f}{C.RESET}")

    print(f"\n  {C.DIM}Analysis completed in {timer}{C.RESET}")

    if getattr(args, 'output', None):
        _save_result(risk, result, args.output)
    return risk


# ─────────────────────────────────────────────────────────────────────────────
# Command: analyze-image
# ─────────────────────────────────────────────────────────────────────────────

def cmd_analyze_image(args):
    """Analyze image for AI generation artifacts."""
    print_header()

    if not args.input or not os.path.exists(args.input):
        print(f"{C.RED}Error: Image file not found: {getattr(args, 'input', 'none')}{C.RESET}")
        sys.exit(1)

    print(f"  Analyzing image: {args.input}...\n")
    timer = Timer()

    from deepguard.image_analyzer.deepfake_image import DeepfakeImageDetector
    from deepguard.scoring.risk_scorer import RiskScorer

    detector = DeepfakeImageDetector()
    result = detector.analyze_file(args.input)

    scorer = RiskScorer()
    risk = scorer.score_single(result, context="image")

    print_result_banner(risk, label=sanitize_terminal(os.path.basename(args.input)))
    print_findings(risk.get("all_findings", []))

    sub = result.get("metadata", {}).get("sub_scores", {})
    if sub:
        print(f"\n{C.BOLD}Sub-Detector Scores:{C.RESET}")
        for name, val in sub.items():
            col = score_color(val)
            print(f"  {name:<25} {col}{val:>5.1f}{C.RESET}")

    print(f"\n  {C.DIM}Analysis completed in {timer}{C.RESET}")

    if getattr(args, 'output', None):
        _save_result(risk, result, args.output)
    return risk


# ─────────────────────────────────────────────────────────────────────────────
# Command: analyze-profile
# ─────────────────────────────────────────────────────────────────────────────

def cmd_analyze_profile(args):
    """Analyze social media profile for synthetic indicators."""
    print_header()

    if not args.input or not os.path.exists(args.input):
        print(f"{C.RED}Error: Profile JSON not found: {getattr(args, 'input', 'none')}{C.RESET}")
        sys.exit(1)

    with open(args.input) as f:
        profile_data = json.load(f)

    username = profile_data.get("username", "unknown")
    print(f"  Analyzing profile: @{sanitize_terminal(username)}...\n")
    timer = Timer()

    from deepguard.profile_analyzer.synthetic_profile import SyntheticProfileDetector
    from deepguard.scoring.risk_scorer import RiskScorer

    detector = SyntheticProfileDetector()
    result = detector.analyze(profile_data)

    scorer = RiskScorer()
    risk = scorer.score_single(result, context="profile")

    print_result_banner(risk, label=f"@{sanitize_terminal(username)}")
    print_findings(risk.get("all_findings", []))

    sub = result.get("metadata", {}).get("sub_scores", {})
    if sub:
        print(f"\n{C.BOLD}Sub-Detector Scores:{C.RESET}")
        for name, val in sub.items():
            col = score_color(val)
            print(f"  {name:<25} {col}{val:>5.1f}{C.RESET}")

    print(f"\n  {C.DIM}Analysis completed in {timer}{C.RESET}")

    if getattr(args, 'output', None):
        _save_result(risk, result, args.output)
    return risk


# ─────────────────────────────────────────────────────────────────────────────
# Command: scan-email
# ─────────────────────────────────────────────────────────────────────────────

def cmd_scan_email(args):
    """Full email analysis: text + phishing + URL patterns."""
    print_header()

    if not args.input or not os.path.exists(args.input):
        print(f"{C.RED}Error: Email file not found: {getattr(args, 'input', 'none')}{C.RESET}")
        sys.exit(1)

    filepath = args.input
    print(f"  Scanning email: {filepath}...\n")
    timer = Timer()

    eml = parse_eml(filepath)
    subject = eml['headers'].get('Subject', 'No subject')
    sender = eml['headers'].get('From', 'Unknown sender')
    body = eml['body']

    print(f"  {C.DIM}From:{C.RESET}    {sanitize_terminal(sender)}")
    print(f"  {C.DIM}Subject:{C.RESET} {sanitize_terminal(subject)}\n")

    from deepguard.text_analyzer.llm_detector import LLMDetector
    from deepguard.text_analyzer.phishing_detector import PhishingDetector
    from deepguard.scoring.risk_scorer import RiskScorer
    from deepguard.utils import make_analysis_result

    results = []
    llm = LLMDetector()
    llm_result = llm.analyze(body)
    results.append(llm_result)

    phish = PhishingDetector()
    phish_raw = phish.analyze(body)
    phish_result = make_analysis_result(
        detector="PhishingDetector",
        score=phish_raw["phishing_score"],
        confidence=75.0,
        findings=phish_raw.get("findings", []),
        metadata={"phishing_detail": phish_raw}
    )
    results.append(phish_result)

    scorer = RiskScorer()
    risk = scorer.score(results, context="email")

    print_result_banner(risk, label=sanitize_terminal(subject[:50]))
    print_findings(risk.get("all_findings", []))

    print(f"\n  {C.DIM}AI Crafting Probability: {phish_raw.get('ai_crafted_probability', 0)*100:.1f}%{C.RESET}")
    print(f"  {C.DIM}Analysis completed in {timer}{C.RESET}")

    if getattr(args, 'output', None):
        _save_result(risk, {"llm": llm_result, "phishing": phish_raw}, args.output)
    return risk


# ─────────────────────────────────────────────────────────────────────────────
# Command: report
# ─────────────────────────────────────────────────────────────────────────────

def cmd_report(args):
    """Generate HTML or JSON forensic report from saved results."""
    print_header()

    if not args.input or not os.path.exists(args.input):
        print(f"{C.RED}Error: Results file not found: {getattr(args, 'input', 'none')}{C.RESET}")
        sys.exit(1)

    with open(args.input) as f:
        data = json.load(f)

    fmt = getattr(args, 'format', 'html')
    output_path = getattr(args, 'output', None)

    if not output_path:
        base = os.path.splitext(args.input)[0]
        output_path = f"{base}_report.{fmt}"

    from deepguard.report_generator import ReportGenerator
    from deepguard.scoring.risk_scorer import RiskScorer

    gen = ReportGenerator()
    risk_result = data.get("risk_assessment", data)
    analysis_details = data.get("analysis_details", {})

    if fmt == "html":
        html = gen.generate_html(risk_result, analysis_details, output_path)
        print(f"  {C.GREEN}✓ HTML report saved to: {output_path}{C.RESET}")
    elif fmt == "json":
        gen.generate_json(risk_result, analysis_details, output_path)
        print(f"  {C.GREEN}✓ JSON report saved to: {output_path}{C.RESET}")
    else:
        print(f"{C.RED}Unknown format: {fmt}. Use 'html' or 'json'{C.RESET}")
        sys.exit(1)

    return output_path


# ─────────────────────────────────────────────────────────────────────────────
# Command: demo
# ─────────────────────────────────────────────────────────────────────────────

def cmd_demo(args):
    """Run a demonstration comparing AI vs human content detection."""
    print_header()

    print(f"{C.BOLD}Running DeepGuard Demo{C.RESET}\n")
    print(f"{C.DIM}This demo analyzes sample texts to demonstrate detection capabilities.{C.RESET}\n")

    # ── Text Detection Demo ────────────────────────────────────────────────
    print(f"\n{C.CYAN}{C.BOLD}[1/4] TEXT: LLM Detection{C.RESET}")
    print("─" * 50)

    AI_TEXT = """Furthermore, it is important to note that artificial intelligence represents
a paradigm shift in how we approach complex problems. In today's rapidly evolving
technological landscape, AI systems are leveraging advanced machine learning algorithms
to optimize performance across multiple domains. Additionally, these transformative
technologies are seamlessly integrating with existing infrastructure to provide
comprehensive solutions. In conclusion, the utilization of AI will inevitably lead to
significant improvements in efficiency and productivity. To summarize, organizations
that proactively embrace these innovations will be well-positioned for success."""

    HUMAN_TEXT = """I've been thinking a lot about AI lately — not the sci-fi robot stuff,
but the mundane ways it's creeping into everything. Like, yesterday my email
suggested I write "Please find attached" and I just... didn't? I typed something
awkward and real. That weirdness is kind of the point, isn't it?

My friend Sara (who studies linguistics) bet me $20 that I couldn't spot
AI-written text in a news article. I lost. Twice. The third time I got it
right but only because the article used "utilize" fourteen times. Nobody
does that except AI models and confused freshmen."""

    from deepguard.text_analyzer.llm_detector import LLMDetector
    from deepguard.scoring.risk_scorer import RiskScorer

    det = LLMDetector()
    scorer = RiskScorer()

    print(f"\n  {C.BOLD}Sample 1 (AI-generated):{C.RESET}")
    r1 = det.analyze(AI_TEXT)
    risk1 = scorer.score_single(r1, "text")
    col1 = score_color(risk1['risk_score'])
    print(f"  Score: {col1}{risk1['risk_score']:.1f}/100 — {risk1['risk_label']}{C.RESET} "
          f"(confidence: {risk1['confidence']:.0f}%)")

    print(f"\n  {C.BOLD}Sample 2 (Human-written):{C.RESET}")
    r2 = det.analyze(HUMAN_TEXT)
    risk2 = scorer.score_single(r2, "text")
    col2 = score_color(risk2['risk_score'])
    print(f"  Score: {col2}{risk2['risk_score']:.1f}/100 — {risk2['risk_label']}{C.RESET} "
          f"(confidence: {risk2['confidence']:.0f}%)")

    # Show key metrics
    print(f"\n  {C.BOLD}Key Metrics Comparison:{C.RESET}")
    print(f"  {'Metric':<30} {'AI Text':>12} {'Human Text':>12}")
    print(f"  {'─'*30} {'─'*12} {'─'*12}")
    meta1 = r1.get('metadata', {})
    meta2 = r2.get('metadata', {})
    sub1 = meta1.get('sub_scores', {})
    sub2 = meta2.get('sub_scores', {})
    for key in ['perplexity', 'burstiness', 'vocabulary']:
        v1 = sub1.get(key, 0)
        v2 = sub2.get(key, 0)
        print(f"  {key:<30} {v1:>12.1f} {v2:>12.1f}")

    b1 = meta1.get('burstiness_details', {}).get('sentence_metrics', {})
    b2 = meta2.get('burstiness_details', {}).get('sentence_metrics', {})
    print(f"  {'Sentence CoV':<30} {b1.get('coefficient_of_variation', 0):>12.3f} "
          f"{b2.get('coefficient_of_variation', 0):>12.3f}")

    # ── Phishing Demo ─────────────────────────────────────────────────────
    print(f"\n\n{C.CYAN}{C.BOLD}[2/4] EMAIL: AI Phishing Detection{C.RESET}")
    print("─" * 50)

    PHISHING_EMAIL = """Dear Valued Customer,

We want to inform you that we have detected unusual activity on your account.
As per our security protocols, we kindly request that you verify your identity
immediately to ensure the security of your account and protect your personal information.

Please be advised that failure to verify within 24 hours will result in
the temporary suspension of your account. Furthermore, to maintain the
integrity of our platform and safeguard your sensitive information, we
require your immediate action.

To verify your account, please click here: https://secure-paypal-verify.bit.ly/verify

Thank you for your continued trust in our services. We value your relationship
with us and sincerely apologize for any inconvenience this may cause.

With warm regards,
PayPal Security Team"""

    from deepguard.text_analyzer.phishing_detector import PhishingDetector
    from deepguard.utils import make_analysis_result

    phish = PhishingDetector()
    phish_raw = phish.analyze(PHISHING_EMAIL)

    print(f"\n  {C.BOLD}Sample AI-Crafted Phishing Email:{C.RESET}")
    print(f"  Phishing Score:       {score_color(phish_raw['phishing_score'])}"
          f"{phish_raw['phishing_score']:.1f}/100{C.RESET}")
    print(f"  AI-Crafted Prob:      {phish_raw['ai_crafted_probability']*100:.1f}%")
    print(f"  Is Phishing:          {C.RED if phish_raw['is_phishing'] else C.GREEN}"
          f"{'YES' if phish_raw['is_phishing'] else 'NO'}{C.RESET}")
    print(f"  AI-Crafted:           {C.RED if phish_raw['is_ai_crafted'] else C.GREEN}"
          f"{'YES' if phish_raw['is_ai_crafted'] else 'NO'}{C.RESET}")

    if phish_raw.get('findings'):
        print(f"\n  {C.BOLD}Top Findings:{C.RESET}")
        for f in phish_raw['findings'][:3]:
            col = C.RED if f['severity'] in ('critical', 'high') else C.YELLOW
            print(f"    {col}● {f['description']}{C.RESET}")

    # ── Audio Demo ────────────────────────────────────────────────────────
    print(f"\n\n{C.CYAN}{C.BOLD}[3/4] AUDIO: Deepfake Detection (Synthetic Demo){C.RESET}")
    print("─" * 50)

    from deepguard.audio_analyzer.deepfake_audio import DeepfakeAudioDetector
    from deepguard.audio_analyzer.audio_utils import (
        generate_natural_speech_simulation,
        generate_synthetic_speech_simulation
    )

    audio_det = DeepfakeAudioDetector()

    natural_samples = generate_natural_speech_simulation(duration=3.0, sample_rate=22050)
    synthetic_samples = generate_synthetic_speech_simulation(duration=3.0, sample_rate=22050)

    nat_result = audio_det.analyze_samples(natural_samples, 22050, "natural_speech")
    syn_result = audio_det.analyze_samples(synthetic_samples, 22050, "synthetic_tts")

    print(f"\n  {C.BOLD}Sample 1 (Natural Speech Simulation):{C.RESET}")
    print(f"  Score: {score_color(nat_result['score'])}{nat_result['score']:.1f}/100 — "
          f"{nat_result['risk_label']}{C.RESET} (confidence: {nat_result['confidence']:.0f}%)")
    print(f"\n  {C.BOLD}Sample 2 (Synthetic TTS Simulation):{C.RESET}")
    print(f"  Score: {score_color(syn_result['score'])}{syn_result['score']:.1f}/100 — "
          f"{syn_result['risk_label']}{C.RESET} (confidence: {syn_result['confidence']:.0f}%)")

    # ── Profile Demo ──────────────────────────────────────────────────────
    print(f"\n\n{C.CYAN}{C.BOLD}[4/4] PROFILE: Synthetic Profile Detection{C.RESET}")
    print("─" * 50)

    synthetic_profile = {
        "username": "JohnSmithOfficial83947",
        "display_name": "John Smith",
        "bio": "Passionate about leveraging technology to transform business outcomes. "
               "Thought leader in digital innovation. Entrepreneur and visionary. "
               "Making the world a better place through scalable solutions.",
        "location": "New York, USA",
        "followers": 15420,
        "following": 87,
        "account_age_days": 23,
        "post_count": 847,
        "posts": [
            {"timestamp": "2026-03-30T14:00:00Z", "content": "Furthermore, AI is transforming #business #tech", "likes": 12, "shares": 0},
            {"timestamp": "2026-03-30T14:30:00Z", "content": "Additionally, digital transformation is key #business #innovation", "likes": 11, "shares": 0},
            {"timestamp": "2026-03-30T15:00:00Z", "content": "Moreover, leveraging data drives success #AI #tech", "likes": 12, "shares": 1},
            {"timestamp": "2026-03-30T15:30:00Z", "content": "In conclusion, seamless integration matters #business", "likes": 11, "shares": 0},
            {"timestamp": "2026-03-30T16:00:00Z", "content": "Ultimately, proactive strategies win #tech #business", "likes": 12, "shares": 0},
        ],
        "follower_accounts": [
            {"age_days": 5, "followers": 2, "following": 900, "post_count": 0},
            {"age_days": 8, "followers": 3, "following": 850, "post_count": 1},
            {"age_days": 12, "followers": 1, "following": 920, "post_count": 0},
            {"age_days": 7, "followers": 2, "following": 880, "post_count": 0},
        ]
    }

    from deepguard.profile_analyzer.synthetic_profile import SyntheticProfileDetector
    profile_det = SyntheticProfileDetector()
    profile_result = profile_det.analyze(synthetic_profile)
    profile_risk = scorer.score_single(profile_result, "profile")

    print(f"\n  {C.BOLD}Sample Synthetic Profile (@{synthetic_profile['username']}):{C.RESET}")
    print(f"  Score:    {score_color(profile_risk['risk_score'])}"
          f"{profile_risk['risk_score']:.1f}/100 — {profile_risk['risk_label']}{C.RESET}")
    print(f"  Followers/Following: {synthetic_profile['followers']:,}/{synthetic_profile['following']:,}")
    print(f"  Account Age: {synthetic_profile['account_age_days']} days with {synthetic_profile['post_count']:,} posts")
    if profile_risk.get('all_findings'):
        print(f"\n  {C.BOLD}Top Findings:{C.RESET}")
        for f in profile_risk['all_findings'][:3]:
            col = C.RED if f['severity'] in ('critical', 'high') else C.YELLOW
            print(f"    {col}● {f['description']}{C.RESET}")

    # ── Summary ───────────────────────────────────────────────────────────
    print(f"\n\n{C.CYAN}{C.BOLD}{'═' * 60}")
    print(f"  DeepGuard Demo Complete")
    print(f"{'═' * 60}{C.RESET}")
    print(f"""
  {C.BOLD}Usage:{C.RESET}
    python -m deepguard analyze-text --input suspicious.txt
    python -m deepguard analyze-text --input email.eml --mode phishing
    python -m deepguard analyze-audio --input voice.wav
    python -m deepguard analyze-image --input photo.jpg
    python -m deepguard analyze-profile --input profile.json
    python -m deepguard scan-email --input suspicious.eml
    python -m deepguard report --input results.json --format html

  {C.DIM}Add --output FILE to save results to JSON{C.RESET}
""")


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _save_result(risk: Dict, detail: Dict, output_path: str):
    """Save analysis results to JSON file."""
    from deepguard.report_generator import ReportGenerator
    gen = ReportGenerator()

    if output_path.endswith('.html'):
        gen.generate_html(risk, detail, output_path)
        print(f"\n  {C.GREEN}✓ HTML report saved to: {output_path}{C.RESET}")
    else:
        # Ensure .json extension
        if not output_path.endswith('.json'):
            output_path = output_path.rsplit('.', 1)[0] + '.json' if '.' in output_path else output_path + '.json'
        gen.generate_json(risk, detail, output_path)
        print(f"\n  {C.GREEN}✓ Results saved to: {output_path}{C.RESET}")


# ─────────────────────────────────────────────────────────────────────────────
# Entry Point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        prog="deepguard",
        description="DeepGuard — AI-Generated Content Detection Toolkit",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent(f"""
        Examples:
          python -m deepguard analyze-text --input suspicious.txt
          python -m deepguard analyze-text --input phishing.eml --mode phishing
          python -m deepguard analyze-audio --input voice.wav
          python -m deepguard analyze-image --input profile_photo.jpg
          python -m deepguard analyze-profile --input profile.json
          python -m deepguard scan-email --input suspicious.eml
          python -m deepguard demo

        DeepGuard v{__version__} — Author: Edward Marez — MIT License
        """)
    )

    subparsers = parser.add_subparsers(dest="command", help="Command")

    # analyze-text
    p_text = subparsers.add_parser("analyze-text", help="Analyze text for AI/LLM generation")
    p_text.add_argument("--input", "-i", help="Input file (.txt, .eml, or other text)")
    p_text.add_argument("--text", "-t", help="Direct text string to analyze")
    p_text.add_argument("--mode", choices=["llm", "phishing", "all"], default="llm",
                        help="Detection mode: llm (default), phishing, all")
    p_text.add_argument("--output", "-o", help="Save results to file (.json or .html)")

    # analyze-audio
    p_audio = subparsers.add_parser("analyze-audio", help="Analyze WAV audio for deepfake")
    p_audio.add_argument("--input", "-i", required=True, help="WAV audio file")
    p_audio.add_argument("--output", "-o", help="Save results to file")

    # analyze-image
    p_image = subparsers.add_parser("analyze-image", help="Analyze image for AI generation")
    p_image.add_argument("--input", "-i", required=True, help="Image file")
    p_image.add_argument("--output", "-o", help="Save results to file")

    # analyze-profile
    p_profile = subparsers.add_parser("analyze-profile", help="Analyze social media profile JSON")
    p_profile.add_argument("--input", "-i", required=True, help="Profile JSON file")
    p_profile.add_argument("--output", "-o", help="Save results to file")

    # scan-email
    p_email = subparsers.add_parser("scan-email", help="Full email scan (text + phishing)")
    p_email.add_argument("--input", "-i", required=True, help="Email .eml file")
    p_email.add_argument("--output", "-o", help="Save results to file")

    # report
    p_report = subparsers.add_parser("report", help="Generate report from saved results")
    p_report.add_argument("--input", "-i", required=True, help="Analysis results JSON")
    p_report.add_argument("--format", "-f", choices=["html", "json"], default="html")
    p_report.add_argument("--output", "-o", help="Output file path")

    # demo
    subparsers.add_parser("demo", help="Run demonstration with sample data")

    args = parser.parse_args()

    if args.command is None:
        print_header()
        parser.print_help()
        sys.exit(0)

    commands = {
        "analyze-text": cmd_analyze_text,
        "analyze-audio": cmd_analyze_audio,
        "analyze-image": cmd_analyze_image,
        "analyze-profile": cmd_analyze_profile,
        "scan-email": cmd_scan_email,
        "report": cmd_report,
        "demo": cmd_demo
    }

    cmd_fn = commands.get(args.command)
    if cmd_fn:
        cmd_fn(args)
    else:
        print(f"{C.RED}Unknown command: {args.command}{C.RESET}")
        sys.exit(1)


if __name__ == "__main__":
    main()
