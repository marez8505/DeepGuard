"""
Frequency Domain Analyzer
==========================
FFT-based frequency domain analysis for GAN/diffusion model artifact detection.

GAN-generated images leave characteristic artifacts in the frequency domain:
- "GAN fingerprint": periodic patterns in the power spectrum
- Upsampling artifacts: peaks at f/2 intervals (from transposed convolutions)
- Spectral peaks that don't match natural image statistics
- Abnormal high-frequency content (too much or too little)

Reference: Zhang, X. et al. (2019). "Detecting and Simulating Artifacts in GAN
Fake Images" — demonstrated that GAN fingerprints are visible as periodic
patterns in the 2D DFT of the image.

Author: Edward Marez
License: MIT
"""

import math
from typing import Dict, List, Optional, Tuple
from deepguard.utils import simple_fft, magnitude_spectrum, mean, std_dev, clamp, entropy


class FrequencyAnalyzer:
    """
    FFT-based frequency domain analysis for AI image detection.
    Works with 1D row-by-row FFT analysis on pixel data.
    """

    def analyze(
        self,
        pixels: List[int],
        width: int,
        height: int,
        channels: int = 1
    ) -> Dict:
        """
        Analyze pixel frequency domain for GAN/diffusion artifacts.

        Args:
            pixels: Flat pixel list (0-255)
            width, height: Image dimensions
            channels: Color channels

        Returns:
            Dict with frequency domain analysis results
        """
        if not pixels or width < 8 or height < 8:
            return self._no_data()

        # Convert to grayscale
        if channels == 3:
            gray = [
                int(0.299 * pixels[i*3] + 0.587 * pixels[i*3+1] + 0.114 * pixels[i*3+2])
                for i in range(min(width * height, len(pixels) // 3))
            ]
        else:
            gray = pixels[:width * height]

        # Normalize to [-1, 1]
        normalized = [(v / 127.5) - 1.0 for v in gray]

        # Analyze frequency content row by row (1D FFT)
        row_spectra = self._compute_row_spectra(normalized, width, height)

        # Compute aggregate metrics
        periodic_peaks = self._detect_periodic_peaks(row_spectra, width)
        spectral_uniformity = self._compute_spectral_uniformity(row_spectra)
        high_freq_ratio = self._compute_high_freq_ratio(row_spectra, width)
        spectral_entropy_val = self._compute_spectral_entropy(row_spectra)
        upsampling_artifacts = self._detect_upsampling_artifacts(row_spectra, width)

        ai_prob = self._compute_ai_probability(
            periodic_peaks, spectral_uniformity, high_freq_ratio,
            spectral_entropy_val, upsampling_artifacts
        )

        return {
            "ai_probability": round(ai_prob, 4),
            "periodic_peak_score": round(periodic_peaks, 4),
            "spectral_uniformity": round(spectral_uniformity, 4),
            "high_freq_ratio": round(high_freq_ratio, 4),
            "spectral_entropy": round(spectral_entropy_val, 4),
            "upsampling_artifact_score": round(upsampling_artifacts, 4),
            "rows_analyzed": len(row_spectra),
            "fft_size": width
        }

    # ─────────────────────────────────────────────────────────────────────────

    def _compute_row_spectra(
        self,
        normalized: List[float],
        width: int,
        height: int,
        max_rows: int = 32
    ) -> List[List[float]]:
        """Compute magnitude spectra for sampled rows."""
        row_spectra = []
        step = max(1, height // max_rows)

        for row_idx in range(0, min(height, max_rows * step), step):
            row_start = row_idx * width
            row = normalized[row_start:row_start + width]
            if len(row) < 8:
                continue

            try:
                fft_result = simple_fft(row)
                magnitudes = magnitude_spectrum(fft_result)
                row_spectra.append(magnitudes)
            except Exception:
                continue

        return row_spectra

    def _detect_periodic_peaks(
        self, row_spectra: List[List[float]], width: int
    ) -> float:
        """
        Detect periodic peaks in spectra — signature of GAN upsampling artifacts.
        GAN transposed convolutions cause peaks at f/2, f/4, f/8, etc.
        Returns score 0.0 (no artifacts) to 1.0 (strong artifacts).
        """
        if not row_spectra:
            return 0.0

        # Average spectrum across rows
        min_len = min(len(s) for s in row_spectra)
        if min_len < 4:
            return 0.0

        avg_spectrum = [
            mean([s[i] for s in row_spectra if i < len(s)])
            for i in range(min_len)
        ]

        # Check for peaks at power-of-2 frequency positions
        power2_positions = [min_len // 2, min_len // 4, min_len // 8, min_len // 16]
        power2_positions = [p for p in power2_positions if 2 <= p < len(avg_spectrum)]

        if not power2_positions:
            return 0.0

        overall_mean = mean(avg_spectrum[1:]) or 1e-10  # Skip DC component
        peak_ratios = []
        for pos in power2_positions:
            # Check if there's a peak at this position
            local_max = max(avg_spectrum[max(0, pos-2):min(len(avg_spectrum), pos+3)])
            ratio = local_max / overall_mean
            peak_ratios.append(min(1.0, max(0.0, (ratio - 1.0) / 4.0)))

        return mean(peak_ratios)

    def _compute_spectral_uniformity(self, row_spectra: List[List[float]]) -> float:
        """
        Measure uniformity across row spectra.
        AI images may have suspiciously uniform spectral content across rows.
        Returns 0.0 (varied) to 1.0 (uniform).
        """
        if len(row_spectra) < 2:
            return 0.5

        # Compare spectral shapes between rows
        min_len = min(len(s) for s in row_spectra)
        if min_len < 4:
            return 0.5

        # Normalize each spectrum
        normalized_spectra = []
        for spec in row_spectra:
            spec_max = max(spec[:min_len]) or 1.0
            normalized_spectra.append([v / spec_max for v in spec[:min_len]])

        # Compute variance across rows at each frequency
        freq_variances = []
        for freq_idx in range(1, min_len):  # Skip DC
            freq_vals = [s[freq_idx] for s in normalized_spectra]
            freq_variances.append(std_dev(freq_vals))

        if not freq_variances:
            return 0.5

        mean_variance = mean(freq_variances)
        # Low variance = high uniformity = AI indicator
        uniformity = 1.0 / (1.0 + mean_variance * 10)
        return uniformity

    def _compute_high_freq_ratio(
        self, row_spectra: List[List[float]], width: int
    ) -> float:
        """
        Compute ratio of high-frequency to total spectral energy.
        AI images may have unusual high-frequency content.
        Returns 0.0 (no high-freq) to 1.0 (all high-freq).
        """
        if not row_spectra:
            return 0.0

        min_len = min(len(s) for s in row_spectra)
        if min_len < 4:
            return 0.0

        ratios = []
        cutoff = min_len * 3 // 4  # Upper 25% = "high frequency"

        for spec in row_spectra:
            total = sum(spec[:min_len]) or 1e-10
            high = sum(spec[cutoff:min_len])
            ratios.append(high / total)

        return mean(ratios)

    def _compute_spectral_entropy(self, row_spectra: List[List[float]]) -> float:
        """
        Compute entropy of spectral energy distribution.
        Very low entropy = concentrated energy (tonal) = potential AI artifact.
        Very high entropy = distributed (noise-like) = potential AI artifact (GAN noise).
        """
        if not row_spectra:
            return 0.0

        # Compute average power spectrum
        min_len = min(len(s) for s in row_spectra)
        avg_power = [
            mean([s[i] ** 2 for s in row_spectra if i < len(s)])
            for i in range(1, min_len)  # Skip DC
        ]

        total = sum(avg_power) or 1e-10
        probs = [p / total for p in avg_power if p > 0]
        return entropy(probs)

    def _detect_upsampling_artifacts(
        self, row_spectra: List[List[float]], width: int
    ) -> float:
        """
        Detect transposed convolution upsampling artifacts.
        These appear as "checkerboard" patterns in images and show as
        replicated spectral peaks at regular intervals.
        """
        if not row_spectra or width < 16:
            return 0.0

        min_len = min(len(s) for s in row_spectra)
        if min_len < 8:
            return 0.0

        avg_spectrum = [
            mean([s[i] for s in row_spectra if i < len(s)])
            for i in range(min_len)
        ]

        # Look for regularized patterns: spectrum values at i and i + stride being similar
        strides = [2, 4, 8]
        artifact_scores = []

        for stride in strides:
            if stride >= min_len:
                continue
            correlations = []
            for i in range(1, min_len - stride):
                if avg_spectrum[i] > 1e-10:
                    ratio = avg_spectrum[i + stride] / avg_spectrum[i]
                    correlations.append(abs(math.log(ratio + 1e-10)) if ratio > 0 else 5.0)

            if correlations:
                # Low variance in log-ratios = periodically correlated = artifact
                correlation_uniformity = 1.0 / (1.0 + std_dev(correlations))
                artifact_scores.append(correlation_uniformity)

        return mean(artifact_scores) if artifact_scores else 0.0

    # ─────────────────────────────────────────────────────────────────────────

    def _compute_ai_probability(
        self,
        periodic_peaks: float,
        spectral_uniformity: float,
        high_freq_ratio: float,
        spectral_entropy_val: float,
        upsampling_artifacts: float
    ) -> float:
        """Compute AI probability from frequency domain features."""
        signals = []
        weights = []

        # Periodic peaks: strong GAN fingerprint
        signals.append(periodic_peaks)
        weights.append(0.35)

        # Spectral uniformity: AI = too uniform
        signals.append(spectral_uniformity * 0.9)  # Never quite 1.0
        weights.append(0.20)

        # Upsampling artifacts
        signals.append(upsampling_artifacts)
        weights.append(0.25)

        # High frequency ratio anomaly
        # Natural images: ~5-15% high freq; GAN: can be very low or very high
        if high_freq_ratio < 0.03 or high_freq_ratio > 0.40:
            signals.append(0.65)
        else:
            signals.append(0.25)
        weights.append(0.10)

        # Spectral entropy: very low or very high = anomalous
        # Natural image entropy ~5-7 bits; GAN can be extreme
        if spectral_entropy_val < 3.0 or spectral_entropy_val > 9.0:
            signals.append(0.60)
        else:
            signals.append(0.25)
        weights.append(0.10)

        total_weight = sum(weights) or 1.0
        return clamp(sum(s * w for s, w in zip(signals, weights)) / total_weight)

    def _no_data(self) -> Dict:
        return {
            "ai_probability": 0.5,
            "periodic_peak_score": 0.0,
            "spectral_uniformity": 0.5,
            "high_freq_ratio": 0.0,
            "spectral_entropy": 0.0,
            "upsampling_artifact_score": 0.0,
            "rows_analyzed": 0,
            "error": "insufficient_data"
        }
