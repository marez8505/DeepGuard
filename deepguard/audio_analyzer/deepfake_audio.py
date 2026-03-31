"""
Deepfake Audio Detector
========================
Core audio analysis engine for detecting AI/TTS-generated speech.

Aggregates signals from spectral analysis and voice metrics to
produce a unified deepfake detection score.

Deepfake voice attacks are up 81% year-over-year (2025-2026).
Deepfake-as-a-service platforms enable real-time voice cloning
for corporate impersonation attacks.

Author: Edward Marez
License: MIT
"""

import os
from typing import Dict, List, Optional
from deepguard.utils import (
    clamp, weighted_average, make_analysis_result, make_finding, Timer
)
from deepguard.audio_analyzer.audio_utils import WavFile
from deepguard.audio_analyzer.spectral_analyzer import SpectralAnalyzer
from deepguard.audio_analyzer.voice_metrics import VoiceMetricsAnalyzer


class DeepfakeAudioDetector:
    """
    Main deepfake audio detection engine.

    Analyzes WAV audio files for synthetic speech signatures using:
    1. Spectral Analysis (50%): FFT artifacts, band energy anomalies
    2. Voice Metrics (50%): Pitch jitter, shimmer, silence patterns

    Score interpretation:
        0-25: Likely authentic human speech
       26-50: Low risk, minor synthetic indicators
       51-75: Suspicious, multiple synthetic markers
       76-100: High risk, strong deepfake evidence
    """

    def __init__(self):
        self._spectral = SpectralAnalyzer()
        self._voice = VoiceMetricsAnalyzer()

    def analyze_file(self, filepath: str) -> Dict:
        """
        Analyze a WAV audio file for deepfake indicators.

        Args:
            filepath: Path to WAV file

        Returns:
            Standardized analysis result dict
        """
        timer = Timer()

        if not os.path.exists(filepath):
            return make_analysis_result(
                detector="DeepfakeAudioDetector",
                score=50.0,
                confidence=0.0,
                findings=[make_finding("file_error", f"File not found: {filepath}", "info")],
                metadata={"error": "file_not_found"}
            )

        try:
            wav = WavFile.from_file(filepath)
        except Exception as e:
            return make_analysis_result(
                detector="DeepfakeAudioDetector",
                score=50.0,
                confidence=0.0,
                findings=[make_finding("parse_error", f"Cannot parse audio: {e}", "info")],
                metadata={"error": str(e)}
            )

        return self._analyze_samples(wav, timer, filepath)

    def analyze_samples(
        self,
        samples: List[float],
        sample_rate: int,
        label: str = "audio_buffer"
    ) -> Dict:
        """
        Analyze raw audio samples for deepfake indicators.

        Args:
            samples: List of float audio samples normalized to [-1.0, 1.0]
            sample_rate: Sample rate in Hz
            label: Descriptive label for the analysis

        Returns:
            Standardized analysis result dict
        """
        timer = Timer()
        wav = WavFile.from_samples(samples, sample_rate)
        return self._analyze_samples(wav, timer, label)

    def _analyze_samples(
        self, wav: WavFile, timer: Timer, source_label: str
    ) -> Dict:
        """Core analysis logic."""
        if wav.duration_seconds < 0.5:
            return make_analysis_result(
                detector="DeepfakeAudioDetector",
                score=50.0,
                confidence=15.0,
                findings=[make_finding(
                    "insufficient_audio",
                    f"Audio too short ({wav.duration_seconds:.2f}s). Need at least 0.5s.",
                    "info"
                )],
                metadata={"duration_seconds": wav.duration_seconds}
            )

        # Run analyzers
        spectral_result = self._spectral.analyze(wav.samples, wav.sample_rate)
        voice_result = self._voice.analyze(wav.samples, wav.sample_rate)

        # Combine scores
        spectral_ai = spectral_result.get("ai_probability", 0.5)
        voice_ai = voice_result.get("ai_probability", 0.5)

        # Weight depends on audio length
        if wav.duration_seconds < 2.0:
            # Short audio: spectral analysis more reliable
            composite_ai = 0.65 * spectral_ai + 0.35 * voice_ai
        else:
            composite_ai = 0.50 * spectral_ai + 0.50 * voice_ai

        score = composite_ai * 100
        confidence = self._estimate_confidence(wav, spectral_result, voice_result)
        findings = self._generate_findings(spectral_result, voice_result, score)

        return make_analysis_result(
            detector="DeepfakeAudioDetector",
            score=score,
            confidence=confidence,
            findings=findings,
            metadata={
                "source": source_label,
                "audio_info": wav.info,
                "spectral_analysis": spectral_result,
                "voice_metrics": voice_result,
                "sub_scores": {
                    "spectral": round(spectral_ai * 100, 2),
                    "voice_metrics": round(voice_ai * 100, 2)
                },
                "analysis_time_ms": round(timer.elapsed_ms(), 2)
            }
        )

    def _estimate_confidence(
        self, wav: WavFile, spectral: Dict, voice: Dict
    ) -> float:
        """Estimate confidence based on audio quality and length."""
        # Base from duration
        duration = wav.duration_seconds
        if duration < 1.0:
            base = 30.0
        elif duration < 3.0:
            base = 55.0
        elif duration < 10.0:
            base = 70.0
        else:
            base = 80.0

        # Agreement bonus
        s_ai = spectral.get("ai_probability", 0.5)
        v_ai = voice.get("ai_probability", 0.5)
        diff = abs(s_ai - v_ai)
        if diff < 0.10:
            base += 12
        elif diff < 0.20:
            base += 5
        else:
            base -= 5

        # Quality indicators
        if spectral.get("tts_artifact_score", 0) > 60:
            base += 8  # Strong artifact detected → high confidence

        return round(clamp(base, 10.0, 95.0), 2)

    def _generate_findings(
        self, spectral: Dict, voice: Dict, score: float
    ) -> List[Dict]:
        """Generate human-readable findings."""
        findings = []

        # Spectral findings
        artifact_score = spectral.get("tts_artifact_score", 0)
        if artifact_score > 50:
            findings.append(make_finding(
                "tts_spectral_artifacts",
                f"TTS spectral artifacts detected (score: {artifact_score:.1f}/100)",
                "high",
                evidence=(
                    f"Spectral flatness: {spectral.get('spectral_flatness', 0):.3f}, "
                    f"High-freq cutoff: {spectral.get('high_freq_cutoff_hz', 0):.0f}Hz, "
                    f"Spectral periodicity: {spectral.get('spectral_periodicity', 0):.3f}"
                ),
                score_contribution=round(artifact_score * 0.3, 2)
            ))
        elif artifact_score > 25:
            findings.append(make_finding(
                "moderate_spectral_anomalies",
                f"Moderate spectral anomalies detected (score: {artifact_score:.1f}/100)",
                "medium",
                evidence=f"Band anomaly score: {spectral.get('band_anomaly_score', 0):.1f}/100",
                score_contribution=round(artifact_score * 0.2, 2)
            ))

        band_anomaly = spectral.get("band_anomaly_score", 0)
        if band_anomaly > 40:
            findings.append(make_finding(
                "frequency_band_anomaly",
                "Frequency band energy distribution differs from natural speech",
                "high" if band_anomaly > 60 else "medium",
                evidence=f"Band anomaly score: {band_anomaly:.1f}/100",
                score_contribution=round(band_anomaly * 0.15, 2)
            ))

        # Voice metric findings
        pitch = voice.get("pitch_metrics", {})
        jitter = pitch.get("jitter_percent", -1)
        if jitter >= 0 and jitter < 0.1:
            findings.append(make_finding(
                "low_pitch_jitter",
                f"Unnaturally low pitch jitter ({jitter:.3f}%) — deepfake voice signature",
                "high",
                evidence=f"Natural speech jitter: ~0.5%, TTS jitter: ~0.05%",
                score_contribution=20.0
            ))

        shimmer = voice.get("shimmer_metrics", {})
        shimmer_db = shimmer.get("shimmer_db", -1)
        if shimmer_db >= 0 and shimmer_db < 0.05:
            findings.append(make_finding(
                "low_shimmer",
                f"Unnaturally low shimmer ({shimmer_db:.3f}dB) — amplitude too consistent",
                "high",
                evidence="Synthetic voices have near-zero shimmer; natural speech has 0.3-0.5dB",
                score_contribution=15.0
            ))

        silence = voice.get("silence_metrics", {})
        uniformity = silence.get("uniformity_score", 0)
        if uniformity > 0.75:
            findings.append(make_finding(
                "uniform_silence_patterns",
                f"Unnaturally uniform pause durations (uniformity: {uniformity:.3f})",
                "medium",
                evidence=(
                    f"Silence CoV: {silence.get('silence_duration_cov', 0):.3f} "
                    f"(natural: >0.4, TTS: <0.15)"
                ),
                score_contribution=12.0
            ))

        # High-freq cutoff finding
        cutoff = spectral.get("high_freq_cutoff_hz", 0)
        if 0 < cutoff < 8000:
            findings.append(make_finding(
                "limited_frequency_bandwidth",
                f"Audio bandwidth limited to {cutoff:.0f}Hz — characteristic of TTS systems",
                "medium",
                evidence="Many TTS systems use 8kHz or 16kHz bandwidth limits",
                score_contribution=10.0
            ))

        return findings
