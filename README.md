# ⬡ DeepGuard

> **AI-Generated Content Detection Toolkit** — Statistical forensics for LLM-generated phishing text, deepfake audio signatures, AI-generated images, and synthetic social media profiles.

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Zero Dependencies](https://img.shields.io/badge/Dependencies-Zero%20Required-brightgreen)](requirements.txt)
[![Author](https://img.shields.io/badge/Author-Edward%20Marez-purple)](https://github.com/edwardmarez)

---

## The AI Threat Landscape

We are living through the fastest transformation in the history of social engineering. The barrier to entry for sophisticated deception has collapsed to near zero. The results are measurable and alarming:

| Threat Vector | Statistic | Source |
|---|---|---|
| AI-generated phishing open rate | **72%** (vs. 36% traditional) | Cybersecurity industry reports, 2025 |
| Deepfake voice attacks YoY | **+81%** (2024→2026) | Enterprise security benchmarks |
| Deepfake-as-a-Service in corporate impersonation | **30%** of incidents | Incident response aggregates |
| Time to clone a voice from audio samples | **< 3 seconds** | Public TTS research, 2025 |
| Cost to generate a convincing deepfake video | **< $1** | Cloud AI pricing |

These aren't future concerns. They are the current operational reality:

- **2025**: A finance employee wired $25 million after a deepfake video call impersonated the CFO
- **2025-2026**: AI-crafted spear-phishing emails — grammatically perfect, contextually precise — achieve double the click rates of traditional phishing because they eliminate the "tells" humans trained themselves to spot
- **2026**: Synthetic social media personas, backed by AI-generated profile photos and bot posting networks, operate at scale in corporate espionage, influence operations, and romance scams

**DeepGuard fights back.** Using statistical analysis grounded in computer science and linguistics research — the same methods used by academic AI-content detection systems — it identifies the invisible fingerprints that AI generation leaves behind.

---

## What DeepGuard Detects

```
┌─────────────────────────────────────────────────────────────────┐
│                         DeepGuard                               │
│                                                                 │
│  📄 Text Analysis        🎙 Audio Analysis                      │
│  ├── Perplexity          ├── Spectral artifacts                 │
│  ├── Burstiness          ├── Pitch jitter (TTS has none)        │
│  ├── Vocabulary richness ├── Shimmer analysis                   │
│  └── Phishing patterns   └── Silence uniformity                 │
│                                                                 │
│  🖼 Image Analysis        👤 Profile Analysis                   │
│  ├── FFT fingerprinting  ├── Bio LLM detection                  │
│  ├── GAN artifacts       ├── Posting pattern timing             │
│  ├── Face symmetry       ├── Follower quality scoring           │
│  └── Metadata forensics  └── Network clustering analysis        │
│                                                                 │
│  → Unified 0-100 Risk Score  → Forensic HTML/JSON Reports       │
└─────────────────────────────────────────────────────────────────┘
```

---

## Quick Start

```bash
# Clone and run immediately — zero required dependencies
git clone https://github.com/edwardmarez/deepguard
cd deepguard

# Run the full demonstration
python -m deepguard demo

# Analyze a suspicious email
python -m deepguard analyze-text --input suspicious_email.txt --mode phishing

# Analyze a voice message
python -m deepguard analyze-audio --input voice_message.wav

# Check a profile photo
python -m deepguard analyze-image --input profile_photo.jpg

# Inspect a social media profile
python -m deepguard analyze-profile --input profile.json

# Full email scan (text + phishing + URL analysis)
python -m deepguard scan-email --input suspicious.eml

# Generate HTML forensic report
python -m deepguard report --input results.json --format html
```

**No pip install required.** DeepGuard's core engine runs on Python 3.8+ standard library exclusively. All mathematical analysis is implemented from scratch: FFT, statistical models, perplexity estimation, spectral analysis — zero external dependencies.

---

## Installation

```bash
# Basic install (zero-dependency mode)
pip install -e .

# Full install (enhanced image formats + HTML reports)
pip install -e ".[full]"

# Development (includes test runner)
pip install -e ".[dev]"
```

---

## How AI Content Differs from Human Content

### The Perplexity Gap

**Perplexity** measures how "surprised" a language model is by a piece of text. AI language models generate text by selecting high-probability continuations — they minimize their own surprise. The result is text that is statistically *too predictable*.

```
Low Perplexity (< 100)  →  Highly predictable  →  Likely AI
High Perplexity (> 200) →  Surprising/varied   →  Likely Human
```

Human writers take unexpected paths — idiomatic expressions, mid-sentence pivots, unexplained references, non-sequiturs. AI models produce text that sits comfortably within expected statistical distributions.

### The Burstiness Signature — The Key Differentiator

**Burstiness** is the statistical property that makes human writing recognizably human. The term comes from complex systems research: human behavior is *bursty* — punctuated by sudden changes, not uniform and rhythmic.

```python
# Human text: sentence lengths vary wildly
human_lengths = [4, 23, 8, 31, 3, 17, 45, 7, 12, 2, 38]
# CoV = std/mean = 1.1    ← High variance = bursty = human

# AI text: sentence lengths are unnaturally uniform
ai_lengths = [18, 19, 20, 18, 21, 19, 18, 20, 19, 21, 20]
# CoV = std/mean = 0.06   ← Low variance = uniform = AI
```

DeepGuard's BurstinessAnalyzer computes the **burstiness parameter** `B = (σ - μ) / (σ + μ)`:

- `B → 1`: Highly bursty (human)
- `B → 0`: Poisson-distributed (random)
- `B → -1`: Perfectly regular (machine)

AI text consistently produces `B < -0.5` while human prose yields `B > 0.1`.

### The AI Vocabulary Fingerprint

Language models have characteristic word preferences. Certain words appear with anomalous frequency in LLM-generated text:

```
OVERUSED BY AI:  leverage, seamlessly, crucial, delve, comprehensive,
                 furthermore, additionally, groundbreaking, pivotal,
                 robust, streamline, proactive, holistic, nuanced
```

DeepGuard's VocabularyAnalyzer measures:

| Metric | Description | AI Signature |
|--------|-------------|--------------|
| **MATTR** | Moving Average Type-Token Ratio | Moderate and consistent (~0.65) |
| **Hapax Legomena** | Words used exactly once | AI uses fewer (less creative vocabulary) |
| **Yule's K** | Length-independent richness | Higher K = less rich = AI |
| **Brunet's W** | Vocabulary breadth measure | AI falls in characteristic range |
| **AI Overuse Ratio** | Fraction of AI-favored words | Elevated in AI text |

---

## Deepfake Detection Science

### Audio: The Jitter Problem

Natural human speech contains micro-perturbations that vocoders cannot fully replicate:

**Jitter** (pitch period variation): Natural speech jitter is ~0.5%. TTS systems produce jitter < 0.05% — a 10× reduction that's statistically unmistakable.

**Shimmer** (amplitude perturbation): Natural speech shimmer is ~0.3 dB. Synthesized speech shimmer approaches 0.05 dB — near-zero amplitude variation that no natural vocal mechanism produces.

**Silence uniformity**: Human speakers have highly variable pause durations (Coefficient of Variation > 0.4). TTS systems produce unnaturally uniform pauses (CoV < 0.15).

DeepGuard's spectral analysis further examines:
- **Vocoder artifacts**: TTS vocoders leave regular spectral patterns at characteristic frequencies (3.5-4.5kHz, 7-8.5kHz)
- **High-frequency bandwidth**: TTS systems often limit bandwidth to 8kHz or 16kHz with sharp cutoffs absent in natural speech
- **Spectral tilt**: Natural speech rolls off at ~-6 dB/octave; synthesized speech often deviates significantly

### Images: GAN Frequency Fingerprints

The seminal work of **Zhang et al. (2019)** demonstrated that GAN-generated images leave detectable fingerprints in the 2D DFT (Discrete Fourier Transform) of the image. These artifacts arise from:

1. **Transposed convolution upsampling**: GANs use transposed convolutions to increase spatial resolution. These operations produce periodic spectral peaks at power-of-2 frequency positions (f/2, f/4, f/8...).

2. **Checkerboard artifacts**: The stride patterns in transposed convolution create pixel-level checkerboard patterns visible as spectral peaks.

3. **Noise pattern absence**: Real photographs contain consistent, camera-specific sensor noise (Photo Response Non-Uniformity, PRNU). AI-generated images either lack this noise entirely or have inconsistently distributed noise.

4. **Facial symmetry**: Diffusion models and GANs trained on face datasets produce faces with unnaturally high bilateral symmetry. Natural faces have 8-35% left-right asymmetry; AI-generated faces often show < 5% asymmetry.

```
Natural Photo FFT:        AI-Generated Image FFT:
  Low DC, varied           Strong DC, periodic
  ~~~~~~~~~~~~~~~~~~~~     |||||||||||||||||||
  ~~~~~~~~~~~~~~~~~~~~~    |||||||||||||||||||
  uniform spectral noise   peaks at N/2, N/4, N/8
```

---

## Architecture

```
deepguard/
├── text_analyzer/
│   ├── llm_detector.py          # Ensemble detection engine
│   ├── perplexity_estimator.py  # N-gram perplexity with Laplace smoothing
│   ├── burstiness_analyzer.py   # Sentence variance, paragraph structure
│   ├── vocabulary_analyzer.py   # TTR, MATTR, Hapax, Yule's K, Brunet's W
│   └── phishing_detector.py     # AI phishing pattern recognition
├── audio_analyzer/
│   ├── deepfake_audio.py        # Core audio detection engine
│   ├── spectral_analyzer.py     # FFT spectral analysis (pure Python)
│   ├── voice_metrics.py         # Pitch, jitter, shimmer, silence
│   └── audio_utils.py           # WAV parser (struct module, no numpy)
├── image_analyzer/
│   ├── deepfake_image.py        # Core image detection engine
│   ├── frequency_analyzer.py    # 1D FFT row analysis, periodic peak detection
│   ├── facial_analyzer.py       # Bilateral symmetry, texture analysis
│   ├── metadata_analyzer.py     # EXIF forensics, AI generator markers
│   └── noise_analyzer.py        # Sensor noise patterns, PRNU
├── profile_analyzer/
│   ├── synthetic_profile.py     # Orchestration engine
│   ├── behavior_analyzer.py     # Posting timing, velocity, engagement
│   └── network_analyzer.py      # Follower quality, network clustering
├── scoring/
│   ├── risk_scorer.py           # Unified 0-100 risk scoring
│   └── confidence_engine.py     # Confidence calibration, Platt scaling
├── report_generator.py          # HTML and JSON forensic reports
├── main.py                      # CLI entry point
└── utils.py                     # Pure-Python FFT, statistics, text utilities
```

### Risk Score Scale

| Score | Level | Meaning |
|-------|-------|---------|
| 0–25 | Likely Authentic | No significant AI indicators |
| 26–50 | Low Risk | Minor AI indicators present |
| 51–75 | Suspicious | Multiple AI indicators detected |
| 76–100 | High Risk | Strong AI generation evidence |

Each score includes a **confidence interval** and **evidence breakdown** with individual findings classified as INFO / LOW / MEDIUM / HIGH / CRITICAL.

---

## Sample Output

```
╔══════════════════════════════════════════════════════════╗
║  ⬡  DeepGuard v1.0.0                                    ║
║     AI-Generated Content Detection Toolkit              ║
╚══════════════════════════════════════════════════════════╝

  Analyzing text (1248 chars, mode=phishing)...

────────────────────────────────────────────────────────────
  Source: suspicious_email.eml
  Risk Score: 84.3/100 — High Risk
  Confidence: 78.5%
  [████████████████████████████████░░░░░░░░] 84.3%
────────────────────────────────────────────────────────────

Findings:
  ● [CRITICAL] credential_harvesting
    Found 2 credential harvesting phrase(s)
    → Evidence: enter your password; verify your account details

  ● [HIGH] brand_impersonation
    Brand impersonation detected: paypal
    → Evidence: Brands referenced: paypal

  ◉ [HIGH] ai_formality_mismatch
    Unnaturally formal/polished language combined with high urgency — AI phishing signature
    → Evidence: High urgency (4 indicators) combined with formal language (3 indicators)

  ◎ [MEDIUM] urgency_patterns
    Found 3 AI-crafted urgency phrase(s)
    → Evidence: account will be suspended; verify your account immediately; unusual activity detected

Sub-Detector Scores:
  perplexity             72.4  ██████████████
  burstiness             81.2  ████████████████
  vocabulary             68.9  █████████████
```

---

## API Usage

```python
from deepguard.text_analyzer.llm_detector import LLMDetector
from deepguard.text_analyzer.phishing_detector import PhishingDetector
from deepguard.audio_analyzer.deepfake_audio import DeepfakeAudioDetector
from deepguard.image_analyzer.deepfake_image import DeepfakeImageDetector
from deepguard.profile_analyzer.synthetic_profile import SyntheticProfileDetector
from deepguard.scoring.risk_scorer import RiskScorer
from deepguard.report_generator import ReportGenerator

# Text analysis
detector = LLMDetector()
result = detector.analyze("Your suspicious text here...")
# result["score"] → 0-100
# result["risk_label"] → "High Risk" | "Suspicious" | "Low Risk" | "Likely Authentic"
# result["findings"] → list of evidence items

# Phishing analysis
phisher = PhishingDetector()
phish_result = phisher.analyze(email_body)
# phish_result["is_phishing"] → bool
# phish_result["ai_crafted_probability"] → 0.0-1.0

# Audio analysis (WAV file)
audio_det = DeepfakeAudioDetector()
audio_result = audio_det.analyze_file("voice_message.wav")

# Audio from raw samples
audio_result = audio_det.analyze_samples(samples, sample_rate=22050)

# Image analysis
image_det = DeepfakeImageDetector()
image_result = image_det.analyze_file("profile_photo.jpg")

# Profile analysis
profile_det = SyntheticProfileDetector()
profile_result = profile_det.analyze(profile_json_dict)

# Unified risk scoring
scorer = RiskScorer()
risk = scorer.score([result, phish_result], context="email")
print(scorer.create_summary(risk))

# Generate HTML forensic report
gen = ReportGenerator()
html = gen.generate_html(risk, image_result, output_path="report.html")
```

---

## Implementation Notes

### Pure Python Implementations

DeepGuard implements all mathematical operations from scratch using Python's standard library:

**Cooley-Tukey FFT** (`utils.py`):
```python
def _fft_recursive(x: List[complex]) -> List[complex]:
    n = len(x)
    if n <= 1: return x
    even = _fft_recursive(x[::2])
    odd = _fft_recursive(x[1::2])
    t = [exp(-2πi·k/n) * odd[k % (n//2)] for k in range(n//2)]
    return [even[k] + t[k] for k in range(n//2)] + [even[k] - t[k] for k in range(n//2)]
```

**Burstiness Parameter** (from Goh & Barabási, 2008):
```
B = (σ - μ) / (σ + μ)   where σ=std, μ=mean of sentence lengths
B ∈ [-1, 1]: -1 = perfectly regular, +1 = maximally bursty
```

**Yule's K Characteristic** (Yule, 1944):
```
K = 10⁴ × (Σ V(m,N)·m² - N) / N²
where V(m,N) = number of words appearing exactly m times
Lower K = richer vocabulary
```

**WAV File Parsing** (struct module, RIFF format):
```python
# Pure struct-based WAV parsing — no numpy, no scipy
with open(filepath, 'rb') as f:
    chunk_id = f.read(4)        # b'RIFF'
    chunk_size = struct.unpack('<I', f.read(4))[0]
    wave_id = f.read(4)         # b'WAVE'
    # ... parse fmt and data subchunks
```

---

## Running Tests

```bash
# Run all tests
python -m pytest tests/ -v

# Run specific test module
python -m pytest tests/test_llm_detector.py -v
python -m pytest tests/test_phishing_detector.py -v
python -m pytest tests/test_audio_analyzer.py -v
python -m pytest tests/test_image_analyzer.py -v
python -m pytest tests/test_profile_analyzer.py -v

# Run with coverage
python -m pytest tests/ --cov=deepguard --cov-report=term-missing
```

---

## Generating Sample Data

```bash
# Generate WAV audio and PPM image test files
python sample_data/generate_samples.py

# Then analyze them
python -m deepguard analyze-audio --input sample_data/synthetic_tts.wav
python -m deepguard analyze-image --input sample_data/ai_generated_face.ppm
python -m deepguard analyze-profile --input sample_data/sample_profile.json
python -m deepguard scan-email --input sample_data/ai_phishing_email.eml
```

---

## Academic Context — CSIS-3352: Artificial Intelligence

This project applies core concepts from CSIS-3352:

| Course Concept | DeepGuard Implementation |
|---|---|
| **Language Models & Perplexity** | N-gram perplexity estimation against English reference corpus |
| **Statistical NLP** | Type-Token Ratio, Hapax Legomena, Yule's K, Brunet's W |
| **Signal Processing** | Pure-Python Cooley-Tukey FFT for audio/image spectral analysis |
| **Feature Engineering** | Burstiness parameter, formant analysis, noise pattern extraction |
| **Ensemble Methods** | Weighted voting across independent detection signals |
| **Confidence Calibration** | Platt scaling principles for probability calibration |
| **AI Ethics** | Defensive application of AI detection for security and trust |

The burstiness detection methodology draws from Goh & Barabási (2008) and Kim & Otter (2014). The frequency-domain GAN detection approach is grounded in Zhang et al. (2019). Phishing linguistic analysis builds on Benes et al. (2023).

---

## Limitations

DeepGuard uses statistical heuristics, not trained classifiers. Implications:

- **False positives**: Unusually uniform human writing may score as suspicious
- **False negatives**: Heavily post-processed AI content may evade some detectors
- **Text length**: Analysis below ~50 words has reduced confidence
- **Audio quality**: Lossy-compressed audio (MP3 converted to WAV) may reduce spectral accuracy
- **Image format**: JPEG analysis benefits from PIL; PPM/PGM is natively supported

All scores should be interpreted as **evidence indicators**, not definitive verdicts. Use in combination with human judgment for high-stakes decisions.

---

## Roadmap

- [ ] Trained neural classifier ensemble (optional heavy-dependency mode)
- [ ] Real-time audio streaming analysis
- [ ] Browser extension integration API
- [ ] STIX/TAXII threat intelligence format export
- [ ] Extended image EXIF chain-of-custody analysis
- [ ] Multilingual text detection (currently optimized for English)

---

## Contributing

Pull requests welcome. Areas especially needed:
- Expanded phishing pattern database
- Non-English n-gram models
- Voice baseline data from diverse speakers
- Test cases with real-world deepfake samples

Please ensure all tests pass before submitting: `python -m pytest tests/ -v`

---

## License

MIT License — Copyright (c) 2026 Edward Marez

See [LICENSE](LICENSE) for full text.

---

## References

- Goh, K. I., & Barabási, A. L. (2008). Burstiness and memory in complex systems. *EPL*, 81(4).
- Zhang, X., Karaman, S., & Chang, S. F. (2019). Detecting and simulating artifacts in GAN fake images. *IEEE WIFS*.
- Shannon, C. E. (1951). Prediction and entropy of printed English. *Bell System Technical Journal*, 30(1).
- Yule, G. U. (1944). *The Statistical Study of Literary Vocabulary*. Cambridge University Press.
- Klatt, D. H. (1987). Review of text-to-speech conversion for English. *JASA*, 82(3).
- Benes, J. et al. (2023). Detecting AI-generated phishing: Linguistic patterns and statistical approaches.
- Kim, E., & Otter, D. (2014). Distinguishing human-generated from machine-generated text. *ACL Workshop*.

---

*DeepGuard v1.0.0 — Built as a portfolio project demonstrating AI security research and pure-Python implementation of detection algorithms.*
