"""
Spectral Analyzer
=================
FFT-based spectral analysis for deepfake audio detection.

Key signals:
- Spectral artifacts at characteristic TTS/vocoder frequencies
- Frequency band energy distribution anomalies
- High-frequency cutoffs typical of neural TTS systems
- Periodic spectral patterns (vocoder harmonics)

Author: Edward Marez
License: MIT
"""

import math
from typing import Dict, List, Optional, Tuple
from deepguard.utils import simple_fft, magnitude_spectrum, mean, std_dev, clamp


class SpectralAnalyzer:
    """
    Performs FFT-based spectral analysis on audio samples to detect
    characteristics of synthetic/deepfake speech generation.
    """

    # TTS systems often exhibit artifacts in these frequency ranges (Hz)
    TTS_ARTIFACT_BANDS = [
        (3500, 4500),    # Neural TTS bandwidth cutoff zone
        (7000, 8500),    # Vocoder harmonic zone
        (11000, 12500),  # High-frequency aliasing zone
    ]

    # Natural speech energy distribution (approximate)
    NATURAL_ENERGY_BANDS = {
        "sub_bass": (20, 80, 0.02),       # (low, high, expected_ratio)
        "bass": (80, 300, 0.15),
        "low_mid": (300, 800, 0.35),
        "mid": (800, 2500, 0.28),
        "high_mid": (2500, 5000, 0.12),
        "presence": (5000, 8000, 0.06),
        "air": (8000, 20000, 0.02),
    }

    def analyze(self, samples: List[float], sample_rate: int) -> Dict:
        """
        Full spectral analysis.

        Returns:
            - spectral_flatness: float (0=tonal, 1=noisy)
            - tts_artifact_score: float 0-100
            - band_anomaly_score: float 0-100
            - high_freq_cutoff_hz: approximate cutoff frequency
            - ai_probability: float 0.0-1.0
        """
        if len(samples) < 512:
            return self._insufficient_audio()

        # Use first 4096 samples (or pad) for FFT
        frame_size = min(4096, len(samples))
        # Round down to power of 2
        fft_size = 1
        while fft_size * 2 <= frame_size:
            fft_size *= 2

        # Apply Hann window
        frame = samples[:fft_size]
        n = len(frame)
        windowed = [
            frame[i] * (0.5 - 0.5 * math.cos(2 * math.pi * i / (n - 1)))
            for i in range(n)
        ]

        # Compute FFT
        fft_result = simple_fft(windowed)
        mag_spectrum = magnitude_spectrum(fft_result)

        # Compute power spectrum (magnitude squared)
        power_spectrum = [m * m for m in mag_spectrum]
        total_power = sum(power_spectrum) or 1e-10

        # Frequency resolution
        freq_resolution = sample_rate / (2 * len(mag_spectrum))

        # Analysis
        spectral_flatness = self._compute_spectral_flatness(power_spectrum)
        band_energies = self._compute_band_energies(
            power_spectrum, freq_resolution, total_power
        )
        artifact_score = self._detect_tts_artifacts(
            mag_spectrum, power_spectrum, freq_resolution
        )
        band_anomaly = self._compute_band_anomaly(band_energies)
        cutoff_hz = self._estimate_high_freq_cutoff(
            power_spectrum, freq_resolution
        )
        spectral_tilt = self._compute_spectral_tilt(
            power_spectrum, freq_resolution
        )
        periodicity = self._compute_spectral_periodicity(mag_spectrum)

        ai_prob = self._compute_ai_probability(
            spectral_flatness, artifact_score, band_anomaly,
            cutoff_hz, sample_rate, spectral_tilt, periodicity
        )

        return {
            "ai_probability": round(ai_prob, 4),
            "spectral_flatness": round(spectral_flatness, 4),
            "tts_artifact_score": round(artifact_score, 2),
            "band_anomaly_score": round(band_anomaly, 2),
            "high_freq_cutoff_hz": round(cutoff_hz, 0),
            "spectral_tilt_db_oct": round(spectral_tilt, 2),
            "spectral_periodicity": round(periodicity, 4),
            "band_energies": {k: round(v, 6) for k, v in band_energies.items()},
            "fft_size": fft_size,
            "freq_resolution_hz": round(freq_resolution, 2)
        }

    # ─────────────────────────────────────────────────────────────────────────
    # Spectral Features
    # ─────────────────────────────────────────────────────────────────────────

    def _compute_spectral_flatness(self, power_spectrum: List[float]) -> float:
        """
        Spectral flatness (Wiener entropy): geometric_mean / arithmetic_mean.
        0 = pure tone, 1 = white noise.
        Natural speech is moderately flat; TTS can be too tonal or too uniform.
        """
        nonzero = [max(1e-10, p) for p in power_spectrum if p > 1e-12]
        if not nonzero:
            return 0.0

        # Geometric mean via log
        log_sum = sum(math.log(p) for p in nonzero)
        geo_mean = math.exp(log_sum / len(nonzero))
        arith_mean = sum(nonzero) / len(nonzero)

        if arith_mean == 0:
            return 0.0
        return min(1.0, geo_mean / arith_mean)

    def _compute_band_energies(
        self,
        power_spectrum: List[float],
        freq_resolution: float,
        total_power: float
    ) -> Dict[str, float]:
        """Compute energy in each frequency band as fraction of total energy."""
        band_energies = {}
        for band_name, (low, high, _expected) in self.NATURAL_ENERGY_BANDS.items():
            low_bin = int(low / freq_resolution)
            high_bin = int(high / freq_resolution)
            band_power = sum(power_spectrum[low_bin:min(high_bin, len(power_spectrum))])
            band_energies[band_name] = band_power / total_power
        return band_energies

    def _detect_tts_artifacts(
        self,
        mag_spectrum: List[float],
        power_spectrum: List[float],
        freq_resolution: float
    ) -> float:
        """
        Detect TTS-specific spectral artifacts.
        Returns score 0-100 (higher = more TTS artifacts detected).
        """
        artifact_scores = []

        for low_hz, high_hz in self.TTS_ARTIFACT_BANDS:
            low_bin = max(0, int(low_hz / freq_resolution))
            high_bin = min(len(power_spectrum), int(high_hz / freq_resolution))

            if high_bin <= low_bin:
                continue

            band_power = power_spectrum[low_bin:high_bin]
            if not band_power:
                continue

            # Check for suspicious uniformity in band (TTS = too regular)
            if len(band_power) > 4:
                band_std = std_dev(band_power)
                band_mean = mean(band_power)
                uniformity = 1.0 - (band_std / (band_mean + 1e-10))
                if uniformity > 0.7:
                    artifact_scores.append(uniformity * 80)

            # Check for sharp cutoffs (TTS bandwidth limiting)
            if high_bin < len(power_spectrum) - 5:
                before_band = mean(power_spectrum[max(0, low_bin-5):low_bin])
                in_band = mean(power_spectrum[low_bin:high_bin])
                after_band = mean(power_spectrum[high_bin:min(len(power_spectrum), high_bin+5)])
                if before_band > 0 and after_band < before_band * 0.1:
                    # Sharp rolloff detected
                    artifact_scores.append(70.0)

        return min(100.0, mean(artifact_scores) if artifact_scores else 0.0)

    def _compute_band_anomaly(self, band_energies: Dict[str, float]) -> float:
        """
        Compare measured band energy distribution vs expected natural speech.
        Large deviations indicate synthetic speech.
        """
        anomaly_scores = []
        for band_name, (low, high, expected) in self.NATURAL_ENERGY_BANDS.items():
            measured = band_energies.get(band_name, 0.0)
            if expected > 0:
                # Relative deviation from expected
                deviation = abs(measured - expected) / expected
                anomaly_scores.append(min(1.0, deviation))

        if not anomaly_scores:
            return 0.0
        return mean(anomaly_scores) * 100

    def _estimate_high_freq_cutoff(
        self,
        power_spectrum: List[float],
        freq_resolution: float,
        threshold_ratio: float = 0.001
    ) -> float:
        """
        Estimate the high-frequency cutoff of the audio.
        TTS systems often have characteristic bandwidth limitations.
        """
        total_power = sum(power_spectrum) or 1e-10
        cumulative = 0.0
        for i, p in enumerate(reversed(power_spectrum)):
            cumulative += p
            if cumulative / total_power > threshold_ratio:
                cutoff_bin = len(power_spectrum) - i
                return cutoff_bin * freq_resolution
        return len(power_spectrum) * freq_resolution

    def _compute_spectral_tilt(
        self,
        power_spectrum: List[float],
        freq_resolution: float
    ) -> float:
        """
        Compute spectral tilt (dB/octave).
        Natural speech: ~-6 dB/octave
        TTS: can be too flat or too steep
        """
        if len(power_spectrum) < 10:
            return 0.0

        # Compare low (100-300 Hz) vs high (3000-5000 Hz) energy
        low_start = int(100 / freq_resolution)
        low_end = int(300 / freq_resolution)
        high_start = int(3000 / freq_resolution)
        high_end = int(5000 / freq_resolution)

        low_power = sum(power_spectrum[low_start:min(low_end, len(power_spectrum))]) + 1e-10
        high_power = sum(power_spectrum[high_start:min(high_end, len(power_spectrum))]) + 1e-10

        if low_power <= 0:
            return 0.0
        ratio = high_power / low_power
        if ratio <= 0:
            return -60.0
        # Convert to dB, normalize by octaves between centers
        center_low = 200  # Hz
        center_high = 4000  # Hz
        octaves = math.log2(center_high / center_low)
        tilt_db = 10 * math.log10(ratio) / octaves
        return tilt_db

    def _compute_spectral_periodicity(self, mag_spectrum: List[float]) -> float:
        """
        Compute periodicity in the magnitude spectrum.
        Vocoder artifacts show up as regular patterns in the spectrum.
        Returns 0.0 (aperiodic) to 1.0 (highly periodic).
        """
        if len(mag_spectrum) < 64:
            return 0.0

        # Use autocorrelation of magnitude spectrum to find periodicity
        n = min(256, len(mag_spectrum))
        spec_segment = mag_spectrum[:n]
        spec_mean = mean(spec_segment)

        # Normalize
        normalized = [x - spec_mean for x in spec_segment]

        # Autocorrelation at lag 1..n//4
        r0 = sum(x * x for x in normalized) or 1e-10
        max_ac = 0.0
        for lag in range(4, n // 4):
            ac = sum(normalized[i] * normalized[i + lag] for i in range(n - lag))
            max_ac = max(max_ac, abs(ac / r0))

        return min(1.0, max_ac)

    # ─────────────────────────────────────────────────────────────────────────
    # AI Probability
    # ─────────────────────────────────────────────────────────────────────────

    def _compute_ai_probability(
        self,
        spectral_flatness: float,
        artifact_score: float,
        band_anomaly: float,
        cutoff_hz: float,
        sample_rate: int,
        spectral_tilt: float,
        periodicity: float
    ) -> float:
        """Combine spectral features into AI generation probability."""
        signals = []
        weights = []

        # TTS artifacts (strong signal)
        if artifact_score > 50:
            signals.append(0.80)
            weights.append(0.35)
        elif artifact_score > 25:
            signals.append(0.55)
            weights.append(0.30)
        else:
            signals.append(0.25)
            weights.append(0.25)

        # Band anomaly
        signals.append(clamp(band_anomaly / 100, 0.1, 0.9))
        weights.append(0.20)

        # High-freq cutoff: TTS often cuts at 8kHz or 16kHz exactly
        nyquist = sample_rate / 2
        normalized_cutoff = cutoff_hz / nyquist if nyquist > 0 else 1.0
        # TTS cutoffs are very sharp and at exact fractions
        if normalized_cutoff < 0.5:
            signals.append(0.75)  # Very low cutoff — TTS signature
            weights.append(0.20)
        elif normalized_cutoff < 0.7:
            signals.append(0.50)
            weights.append(0.15)
        else:
            signals.append(0.20)
            weights.append(0.10)

        # Spectral tilt: natural = ~-6 dB/oct, TTS = too flat or too steep
        if spectral_tilt is not None:
            tilt_deviation = abs(spectral_tilt - (-6.0))
            if tilt_deviation > 4:
                signals.append(0.70)
                weights.append(0.15)
            elif tilt_deviation > 2:
                signals.append(0.45)
                weights.append(0.10)
            else:
                signals.append(0.20)
                weights.append(0.10)

        # Spectral periodicity: high = vocoder artifacts
        if periodicity > 0.6:
            signals.append(0.80)
            weights.append(0.15)
        elif periodicity > 0.3:
            signals.append(0.50)
            weights.append(0.10)
        else:
            signals.append(0.20)
            weights.append(0.10)

        total_weight = sum(weights) or 1.0
        return clamp(sum(s * w for s, w in zip(signals, weights)) / total_weight)

    def _insufficient_audio(self) -> Dict:
        return {
            "ai_probability": 0.5,
            "spectral_flatness": 0.0,
            "tts_artifact_score": 0.0,
            "band_anomaly_score": 0.0,
            "high_freq_cutoff_hz": 0.0,
            "spectral_tilt_db_oct": 0.0,
            "spectral_periodicity": 0.0,
            "band_energies": {},
            "error": "insufficient_audio"
        }
