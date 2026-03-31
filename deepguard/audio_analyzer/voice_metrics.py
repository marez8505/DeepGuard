"""
Voice Metrics Analyzer
======================
Pitch, formant, jitter, shimmer, and prosodic analysis for
deepfake voice detection.

Key deepfake voice signatures:
- Unnaturally smooth pitch contour (minimal jitter)
- Reduced shimmer (amplitude perturbation)
- Unnaturally uniform pause durations
- Missing micro-prosodic variations

Author: Edward Marez
License: MIT
"""

import math
from typing import Dict, List, Optional, Tuple
from deepguard.audio_analyzer.audio_utils import (
    find_silence_regions, rms_energy, zero_crossing_rate,
    compute_short_time_energy
)
from deepguard.utils import mean, std_dev, clamp, load_model


class VoiceMetricsAnalyzer:
    """
    Analyzes voice-specific metrics for deepfake detection.

    Computes:
    - Pitch (F0) estimation and jitter
    - Shimmer (amplitude perturbation)
    - Harmonics-to-Noise Ratio (HNR) approximation
    - Silence pattern analysis
    - Prosody uniformity
    """

    def __init__(self):
        self._baselines = self._load_baselines()

    def _load_baselines(self) -> Dict:
        try:
            return load_model("voice_baselines.json")
        except FileNotFoundError:
            return {
                "pitch": {"natural_jitter_percent": {"mean": 0.5},
                          "synthetic_jitter_percent": {"mean": 0.05},
                          "pitch_variance_natural_min": 15.0,
                          "pitch_variance_synthetic_max": 8.0},
                "silence": {"natural_silence_uniformity_max": 0.3,
                            "synthetic_silence_uniformity_min": 0.7},
                "shimmer": {"natural_shimmer_db": {"mean": 0.3, "std": 0.1},
                            "synthetic_shimmer_db": {"mean": 0.05, "std": 0.02}}
            }

    def analyze(self, samples: List[float], sample_rate: int) -> Dict:
        """
        Full voice metrics analysis.

        Returns:
            - ai_probability: float 0.0-1.0
            - pitch_metrics: dict
            - shimmer_metrics: dict
            - silence_metrics: dict
            - hnr_estimate: float (dB)
        """
        if not samples or len(samples) < sample_rate * 0.5:
            return self._insufficient_audio()

        pitch_metrics = self._analyze_pitch(samples, sample_rate)
        shimmer_metrics = self._analyze_shimmer(samples, sample_rate)
        silence_metrics = self._analyze_silence_patterns(samples, sample_rate)
        hnr = self._estimate_hnr(samples, sample_rate)
        prosody = self._analyze_prosody(samples, sample_rate)

        ai_prob = self._compute_ai_probability(
            pitch_metrics, shimmer_metrics, silence_metrics, hnr, prosody
        )

        return {
            "ai_probability": round(ai_prob, 4),
            "pitch_metrics": pitch_metrics,
            "shimmer_metrics": shimmer_metrics,
            "silence_metrics": silence_metrics,
            "hnr_estimate_db": round(hnr, 2),
            "prosody_metrics": prosody
        }

    # ─────────────────────────────────────────────────────────────────────────
    # Pitch Analysis
    # ─────────────────────────────────────────────────────────────────────────

    def _analyze_pitch(self, samples: List[float], sample_rate: int) -> Dict:
        """
        Estimate F0 (fundamental frequency) from short frames using autocorrelation.
        Calculates jitter (pitch period perturbation).
        """
        frame_size = int(sample_rate * 0.025)   # 25ms frames
        hop_size = int(sample_rate * 0.010)      # 10ms hop
        min_period = int(sample_rate / 500)       # max 500 Hz
        max_period = int(sample_rate / 50)        # min 50 Hz

        f0_values = []

        for start in range(0, len(samples) - frame_size, hop_size):
            frame = samples[start:start + frame_size]
            f0 = self._autocorr_f0(frame, sample_rate, min_period, max_period)
            if f0 > 0:
                f0_values.append(f0)

        if len(f0_values) < 5:
            return {"f0_mean": 0.0, "f0_std": 0.0, "jitter_percent": 0.0,
                    "voiced_fraction": 0.0, "f0_range": 0.0}

        voiced_fraction = len(f0_values) / max(1, (len(samples) - frame_size) // hop_size)
        f0_mean = mean(f0_values)
        f0_std = std_dev(f0_values)

        # Jitter: cycle-to-cycle pitch variation
        jitter_values = []
        for i in range(1, len(f0_values)):
            if f0_values[i-1] > 0 and f0_values[i] > 0:
                period1 = 1.0 / f0_values[i-1]
                period2 = 1.0 / f0_values[i]
                jitter_values.append(abs(period1 - period2) / period1 * 100)

        jitter_percent = mean(jitter_values) if jitter_values else 0.0

        return {
            "f0_mean_hz": round(f0_mean, 2),
            "f0_std_hz": round(f0_std, 2),
            "f0_range_hz": round(max(f0_values) - min(f0_values), 2),
            "jitter_percent": round(jitter_percent, 4),
            "voiced_fraction": round(voiced_fraction, 4),
            "f0_samples": len(f0_values)
        }

    def _autocorr_f0(
        self, frame: List[float], sample_rate: int,
        min_period: int, max_period: int
    ) -> float:
        """
        Estimate F0 using normalized autocorrelation.
        Returns frequency in Hz, or 0 if unvoiced.
        """
        n = len(frame)
        if n == 0:
            return 0.0

        # Normalize
        energy = sum(s * s for s in frame)
        if energy < 1e-8:
            return 0.0

        # Compute autocorrelation for candidate periods
        r0 = energy
        best_period = 0
        best_ac = 0.0

        for lag in range(min_period, min(max_period + 1, n)):
            ac = sum(frame[i] * frame[i + lag] for i in range(n - lag))
            # Normalize
            r_lag = sum(frame[i + lag] ** 2 for i in range(n - lag))
            norm = math.sqrt(r0 * r_lag + 1e-10)
            normalized_ac = ac / norm

            if normalized_ac > best_ac:
                best_ac = normalized_ac
                best_period = lag

        # Voiced threshold
        if best_ac < 0.3 or best_period == 0:
            return 0.0

        return sample_rate / best_period

    # ─────────────────────────────────────────────────────────────────────────
    # Shimmer Analysis
    # ─────────────────────────────────────────────────────────────────────────

    def _analyze_shimmer(self, samples: List[float], sample_rate: int) -> Dict:
        """
        Calculate shimmer (amplitude perturbation quotient).
        Synthetic voices have very low shimmer — too consistent amplitude.
        """
        frame_size = int(sample_rate * 0.025)  # 25ms
        hop_size = int(sample_rate * 0.010)

        frame_rms_values = []
        for start in range(0, len(samples) - frame_size, hop_size):
            frame = samples[start:start + frame_size]
            rms = math.sqrt(sum(s * s for s in frame) / len(frame))
            if rms > 0.001:  # Only voiced frames
                frame_rms_values.append(rms)

        if len(frame_rms_values) < 5:
            return {"shimmer_db": 0.0, "shimmer_apq3": 0.0, "amplitude_std": 0.0}

        # Shimmer in dB: mean of |A_i - A_{i+1}| / mean(A)
        amplitude_diffs = []
        for i in range(1, len(frame_rms_values)):
            if frame_rms_values[i] > 0 and frame_rms_values[i-1] > 0:
                diff_db = abs(20 * math.log10(frame_rms_values[i] / frame_rms_values[i-1]))
                amplitude_diffs.append(diff_db)

        shimmer_db = mean(amplitude_diffs) if amplitude_diffs else 0.0

        # APQ3: Amplitude Perturbation Quotient (3-point)
        apq3_values = []
        amp = frame_rms_values
        for i in range(1, len(amp) - 1):
            window_mean = (amp[i-1] + amp[i] + amp[i+1]) / 3
            if window_mean > 0:
                apq3_values.append(abs(amp[i] - window_mean) / window_mean * 100)

        apq3 = mean(apq3_values) if apq3_values else 0.0

        return {
            "shimmer_db": round(shimmer_db, 4),
            "shimmer_apq3": round(apq3, 4),
            "amplitude_std": round(std_dev(frame_rms_values), 6),
            "amplitude_mean": round(mean(frame_rms_values), 6),
            "amplitude_cov": round(std_dev(frame_rms_values) / (mean(frame_rms_values) + 1e-10), 4)
        }

    # ─────────────────────────────────────────────────────────────────────────
    # Silence Pattern Analysis
    # ─────────────────────────────────────────────────────────────────────────

    def _analyze_silence_patterns(self, samples: List[float], sample_rate: int) -> Dict:
        """
        Analyze silence/pause patterns. TTS-generated speech has unnaturally
        uniform silence durations; natural speech has variable pauses.
        """
        silence_regions = find_silence_regions(
            samples, sample_rate, threshold=0.015, min_silence_ms=80
        )

        if len(silence_regions) < 2:
            return {
                "num_silences": len(silence_regions),
                "silence_duration_cov": 0.0,
                "uniformity_score": 0.5,
                "total_silence_ratio": 0.0
            }

        durations = [end - start for start, end in silence_regions]
        duration_mean = mean(durations)
        duration_std = std_dev(durations)

        cov = duration_std / duration_mean if duration_mean > 0 else 0.0

        # Uniformity score: low CoV = high uniformity = AI signature
        uniformity = 1.0 / (1.0 + cov * 3)

        total_silence = sum(durations)
        total_duration = len(samples) / sample_rate

        return {
            "num_silences": len(silence_regions),
            "mean_silence_ms": round(duration_mean * 1000, 2),
            "std_silence_ms": round(duration_std * 1000, 2),
            "silence_duration_cov": round(cov, 4),
            "uniformity_score": round(uniformity, 4),
            "total_silence_ratio": round(total_silence / total_duration, 4),
            "min_silence_ms": round(min(durations) * 1000, 2),
            "max_silence_ms": round(max(durations) * 1000, 2)
        }

    # ─────────────────────────────────────────────────────────────────────────
    # HNR Estimation
    # ─────────────────────────────────────────────────────────────────────────

    def _estimate_hnr(self, samples: List[float], sample_rate: int) -> float:
        """
        Estimate Harmonics-to-Noise Ratio (dB) using autocorrelation method.
        Higher HNR = cleaner, more harmonic sound.
        TTS often has suspiciously clean HNR (too high).
        """
        frame_size = int(sample_rate * 0.025)
        if len(samples) < frame_size:
            return 0.0

        frame = samples[:frame_size]
        n = len(frame)
        energy = sum(s * s for s in frame)

        if energy < 1e-10:
            return 0.0

        # Find peak in autocorrelation (lag > min_period)
        min_lag = int(sample_rate / 500)
        max_lag = int(sample_rate / 60)

        r0 = energy
        max_r = 0.0
        for lag in range(min_lag, min(max_lag + 1, n)):
            r = sum(frame[i] * frame[i + lag] for i in range(n - lag))
            max_r = max(max_r, r)

        # HNR calculation
        if r0 <= max_r or r0 == 0:
            return 20.0  # Very clean, potentially synthetic

        hnr = 10 * math.log10(max_r / (r0 - max_r + 1e-10))
        return clamp(hnr, -30.0, 40.0)

    # ─────────────────────────────────────────────────────────────────────────
    # Prosody Analysis
    # ─────────────────────────────────────────────────────────────────────────

    def _analyze_prosody(self, samples: List[float], sample_rate: int) -> Dict:
        """
        Analyze prosodic features (energy contour, rhythm uniformity).
        TTS has unnaturally smooth, predictable prosody.
        """
        energies = compute_short_time_energy(
            samples,
            frame_size=int(sample_rate * 0.025),
            hop_size=int(sample_rate * 0.010)
        )

        if len(energies) < 10:
            return {"energy_cov": 0.0, "prosody_uniformity": 0.5}

        energy_mean = mean(energies)
        energy_std = std_dev(energies)
        energy_cov = energy_std / (energy_mean + 1e-10)

        # Compute energy contour smoothness (second derivative)
        if len(energies) >= 3:
            second_diffs = [
                energies[i] - 2 * energies[i-1] + energies[i-2]
                for i in range(2, len(energies))
            ]
            smoothness = 1.0 / (1.0 + std_dev(second_diffs) * 100)
        else:
            smoothness = 0.5

        # Prosody uniformity: high = TTS signature
        uniformity = 1.0 - min(1.0, energy_cov)

        return {
            "energy_cov": round(energy_cov, 4),
            "prosody_uniformity": round(uniformity, 4),
            "energy_smoothness": round(smoothness, 4),
            "energy_mean": round(energy_mean, 6),
            "energy_std": round(energy_std, 6)
        }

    # ─────────────────────────────────────────────────────────────────────────
    # AI Probability
    # ─────────────────────────────────────────────────────────────────────────

    def _compute_ai_probability(
        self,
        pitch_metrics: Dict,
        shimmer_metrics: Dict,
        silence_metrics: Dict,
        hnr: float,
        prosody: Dict
    ) -> float:
        """Combine voice metrics into AI probability."""
        baselines = self._baselines

        signals = []
        weights = []

        # Jitter: natural ~0.5%, synthetic ~0.05%
        jitter = pitch_metrics.get("jitter_percent", 0.5)
        natural_jitter = baselines.get("pitch", {}).get("natural_jitter_percent", {}).get("mean", 0.5)
        synth_jitter = baselines.get("pitch", {}).get("synthetic_jitter_percent", {}).get("mean", 0.05)
        # Low jitter → high AI probability
        if jitter < synth_jitter * 2:
            signals.append(0.85)
        elif jitter < natural_jitter * 0.5:
            signals.append(0.65)
        elif jitter > natural_jitter:
            signals.append(0.20)
        else:
            signals.append(0.45)
        weights.append(0.25)

        # F0 variance: TTS has lower F0 std
        f0_std = pitch_metrics.get("f0_std_hz", 20.0)
        f0_range = pitch_metrics.get("f0_range_hz", 50.0)
        nat_variance_min = baselines.get("pitch", {}).get("pitch_variance_natural_min", 15.0)
        synth_variance_max = baselines.get("pitch", {}).get("pitch_variance_synthetic_max", 8.0)
        if f0_std < synth_variance_max and pitch_metrics.get("voiced_fraction", 0) > 0.3:
            signals.append(0.80)
        elif f0_std < nat_variance_min:
            signals.append(0.55)
        else:
            signals.append(0.25)
        weights.append(0.20)

        # Shimmer: TTS has very low shimmer
        shimmer = shimmer_metrics.get("shimmer_db", 0.3)
        if shimmer < 0.05 and shimmer_metrics.get("amplitude_mean", 0) > 0.001:
            signals.append(0.85)
        elif shimmer < 0.15:
            signals.append(0.60)
        elif shimmer < 0.5:
            signals.append(0.35)
        else:
            signals.append(0.20)
        weights.append(0.20)

        # Silence uniformity: TTS = very uniform pauses
        uniformity = silence_metrics.get("uniformity_score", 0.5)
        nat_max = baselines.get("silence", {}).get("natural_silence_uniformity_max", 0.3)
        synth_min = baselines.get("silence", {}).get("synthetic_silence_uniformity_min", 0.7)
        if uniformity > synth_min:
            signals.append(0.80)
        elif uniformity > 0.5:
            signals.append(0.55)
        elif uniformity < nat_max:
            signals.append(0.20)
        else:
            signals.append(0.40)
        weights.append(0.20)

        # Prosody uniformity
        prosody_unif = prosody.get("prosody_uniformity", 0.5)
        if prosody_unif > 0.85:
            signals.append(0.75)
        elif prosody_unif > 0.70:
            signals.append(0.55)
        else:
            signals.append(0.25)
        weights.append(0.15)

        total_weight = sum(weights) or 1.0
        return clamp(sum(s * w for s, w in zip(signals, weights)) / total_weight)

    def _insufficient_audio(self) -> Dict:
        return {
            "ai_probability": 0.5,
            "pitch_metrics": {},
            "shimmer_metrics": {},
            "silence_metrics": {},
            "hnr_estimate_db": 0.0,
            "prosody_metrics": {},
            "error": "insufficient_audio"
        }
