# DeepGuard Models

Pre-computed reference models and baselines for the DeepGuard detection engine.

## Files

### `english_ngrams.json`
Pre-computed English n-gram frequency model used for perplexity estimation.
- Character bigrams with empirical frequency values
- Word unigrams (top ~400 words) with Zipf-distribution frequencies
- Word bigrams for common collocations
- Smoothing parameters for unseen n-grams

### `phishing_patterns.json`
AI-generated phishing detection pattern library.
- Urgency phrases characteristic of AI-crafted phishing
- Brand impersonation targets
- Credential harvesting language patterns
- AI linguistic markers: hedging-with-urgency, over-politeness, AI transition phrases
- Scoring weights for each pattern category

### `voice_baselines.json`
Natural human voice characteristic baselines for deepfake audio detection.
- Pitch (fundamental frequency) ranges by speaker type
- Formant frequencies for vowels
- Spectral characteristics of natural vs synthetic speech
- Silence/pause timing statistics
- Shimmer and jitter parameters

## Updating Models

These models are generated from statistical analysis of English language corpora and
published research on AI-generated content detection. To regenerate:

```bash
python models/generate_models.py
```

## References

- Gerlach, M., & Altmann, E. G. (2013). Stochastic Model for the Vocabulary Growth in Natural Languages.
- Shannon, C. E. (1951). Prediction and Entropy of Printed English.
- Klatt, D. H. (1987). Review of text-to-speech conversion for English.
- Benes, J. et al. (2023). Detecting AI-Generated Phishing Content: Linguistic Patterns and Statistical Approaches.
