# DeepGuard Sample Data

Sample files for testing and demonstrating DeepGuard's detection capabilities.

## Included Files

| File | Type | Description |
|------|------|-------------|
| `ai_generated_text.txt` | Text | AI-generated text with characteristic LLM patterns |
| `human_written_text.txt` | Text | Authentic human-written narrative text |
| `ai_phishing_email.eml` | Email | AI-crafted phishing email mimicking PayPal |
| `sample_profile.json` | JSON | Synthetic social media profile data |

## Generated Files (run `generate_samples.py`)

| File | Type | Description |
|------|------|-------------|
| `natural_voice.wav` | Audio | Simulated natural human speech |
| `synthetic_tts.wav` | Audio | Simulated TTS/deepfake voice with artifacts |
| `natural_photo.ppm` | Image | Simulated natural photograph |
| `ai_generated_face.ppm` | Image | Simulated AI-generated face with GAN artifacts |

## Generating Sample Files

```bash
python sample_data/generate_samples.py
```

## Running Analysis on Samples

```bash
# Text analysis
python -m deepguard analyze-text --input sample_data/ai_generated_text.txt
python -m deepguard analyze-text --input sample_data/human_written_text.txt

# Phishing analysis
python -m deepguard analyze-text --input sample_data/ai_phishing_email.eml --mode phishing
python -m deepguard scan-email --input sample_data/ai_phishing_email.eml

# Audio analysis (after generating)
python -m deepguard analyze-audio --input sample_data/natural_voice.wav
python -m deepguard analyze-audio --input sample_data/synthetic_tts.wav

# Image analysis (after generating)
python -m deepguard analyze-image --input sample_data/natural_photo.ppm
python -m deepguard analyze-image --input sample_data/ai_generated_face.ppm

# Profile analysis
python -m deepguard analyze-profile --input sample_data/sample_profile.json
```

## Understanding the Sample Signals

### AI Text Signals (ai_generated_text.txt)
- High density of AI transition phrases: "Furthermore", "Additionally", "Moreover"
- Unnaturally uniform sentence lengths (low burstiness)
- AI overused words: "leverage", "seamlessly", "comprehensive", "proactive"
- Low perplexity (highly predictable text)

### Human Text Signals (human_written_text.txt)
- Variable sentence lengths (natural burstiness)
- Colloquial language and informal register
- Unique, personal vocabulary
- Higher perplexity (less predictable)

### Phishing Email Signals (ai_phishing_email.eml)
- Formal corporate tone + high urgency (AI signature)
- Brand impersonation (PayPal)
- Credential harvesting language
- Suspicious URL pattern
- AI hedging phrases combined with threats

### Synthetic Profile Signals (sample_profile.json)
- Very new account (18 days) with 24,873 followers
- 1,247 posts in 18 days = 69 posts/day (automated)
- Posts every exactly 30 minutes (bot scheduling)
- All posts use AI transition phrases
- 80% of followers are newly created bot accounts
