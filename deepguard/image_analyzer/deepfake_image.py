"""
Deepfake Image Detector
========================
Core image analysis engine for detecting AI-generated images.

Aggregates signals from frequency analysis, noise analysis,
facial symmetry analysis, and metadata analysis.

Author: Edward Marez
License: MIT
"""

import os
from typing import Dict, List, Optional, Tuple
from deepguard.utils import (
    clamp, make_analysis_result, make_finding, Timer
)
from deepguard.image_analyzer.frequency_analyzer import FrequencyAnalyzer
from deepguard.image_analyzer.noise_analyzer import NoiseAnalyzer
from deepguard.image_analyzer.facial_analyzer import FacialAnalyzer
from deepguard.image_analyzer.metadata_analyzer import MetadataAnalyzer


class DeepfakeImageDetector:
    """
    Main AI image detection engine.

    Analyzes images for GAN/diffusion model artifacts using:
    1. Metadata Analysis (25%): EXIF, generator markers, format anomalies
    2. Frequency Analysis (30%): FFT-based GAN fingerprint detection
    3. Noise Analysis (25%): Sensor noise patterns, smoothness
    4. Facial Analysis (20%): Symmetry and proportion analysis (when face detected)

    Score interpretation:
        0-25: Likely authentic photograph
       26-50: Low risk, minor AI indicators
       51-75: Suspicious, multiple AI indicators
       76-100: High risk, strong AI generation evidence
    """

    def __init__(self):
        self._frequency = FrequencyAnalyzer()
        self._noise = NoiseAnalyzer()
        self._facial = FacialAnalyzer()
        self._metadata = MetadataAnalyzer()

    def analyze_file(self, filepath: str) -> Dict:
        """
        Analyze an image file for AI generation indicators.

        Supports: JPEG, PNG, BMP, PGM, PPM (PIL optional for enhanced format support)

        Args:
            filepath: Path to image file

        Returns:
            Standardized analysis result dict
        """
        timer = Timer()

        if not os.path.exists(filepath):
            return make_analysis_result(
                detector="DeepfakeImageDetector",
                score=50.0,
                confidence=0.0,
                findings=[make_finding("file_error", f"File not found: {filepath}", "info")],
                metadata={"error": "file_not_found"}
            )

        # Metadata analysis (works on any format without pixel parsing)
        metadata_result = self._metadata.analyze(filepath)

        # If explicit AI generator found, return immediately with high confidence
        if metadata_result.get("has_ai_markers"):
            generator = metadata_result.get("ai_generator_detected", "unknown AI tool")
            return make_analysis_result(
                detector="DeepfakeImageDetector",
                score=97.0,
                confidence=99.0,
                findings=[make_finding(
                    "confirmed_ai_generator",
                    f"AI generator metadata found in file: {generator}",
                    "critical",
                    evidence=str(metadata_result.get("findings", [])),
                    score_contribution=97.0
                )],
                metadata={
                    "source": filepath,
                    "metadata_analysis": metadata_result,
                    "analysis_time_ms": round(timer.elapsed_ms(), 2),
                    "detection_method": "metadata_marker"
                }
            )

        # Pixel-level analysis
        pixel_data = self._load_pixels(filepath)

        if pixel_data is None:
            # Only metadata analysis available
            meta_score = metadata_result.get("ai_probability", 0.5) * 100
            confidence = 35.0  # Low confidence without pixel data
            findings = metadata_result.get("findings", []) + [
                make_finding(
                    "pixel_analysis_unavailable",
                    "Pixel-level analysis unavailable — install Pillow for full analysis",
                    "info",
                    evidence="pip install Pillow",
                    score_contribution=0
                )
            ]
            return make_analysis_result(
                detector="DeepfakeImageDetector",
                score=meta_score,
                confidence=confidence,
                findings=findings,
                metadata={
                    "source": filepath,
                    "metadata_analysis": metadata_result,
                    "analysis_time_ms": round(timer.elapsed_ms(), 2),
                    "detection_method": "metadata_only"
                }
            )

        pixels, width, height, channels = pixel_data

        # Run pixel analyzers
        freq_result = self._frequency.analyze(pixels, width, height, channels)
        noise_result = self._noise.analyze_pixels(pixels, width, height, channels)
        facial_result = self._facial.analyze(pixels, width, height, channels)

        # Compute composite score
        meta_ai = metadata_result.get("ai_probability", 0.5)
        freq_ai = freq_result.get("ai_probability", 0.5)
        noise_ai = noise_result.get("ai_probability", 0.5)
        facial_ai = facial_result.get("ai_probability", 0.5)

        # Weight based on what was detected
        # If image has faces, weight facial analysis more
        has_face = facial_result.get("asymmetry_index", 0.5) < 0.4  # Simple heuristic
        if has_face:
            weights = [0.20, 0.30, 0.20, 0.30]
        else:
            weights = [0.25, 0.35, 0.30, 0.10]

        composite_ai = sum(p * w for p, w in zip(
            [meta_ai, freq_ai, noise_ai, facial_ai], weights
        ))

        score = composite_ai * 100
        confidence = self._estimate_confidence(
            width, height, metadata_result, freq_result, noise_result
        )
        findings = self._generate_findings(
            metadata_result, freq_result, noise_result, facial_result, score
        )

        return make_analysis_result(
            detector="DeepfakeImageDetector",
            score=score,
            confidence=confidence,
            findings=findings,
            metadata={
                "source": filepath,
                "image_dimensions": f"{width}x{height}",
                "channels": channels,
                "sub_scores": {
                    "metadata": round(meta_ai * 100, 2),
                    "frequency": round(freq_ai * 100, 2),
                    "noise": round(noise_ai * 100, 2),
                    "facial_symmetry": round(facial_ai * 100, 2)
                },
                "metadata_analysis": metadata_result,
                "frequency_analysis": freq_result,
                "noise_analysis": noise_result,
                "facial_analysis": facial_result,
                "analysis_time_ms": round(timer.elapsed_ms(), 2)
            }
        )

    def analyze_pixels(
        self,
        pixels: List[int],
        width: int,
        height: int,
        channels: int = 1
    ) -> Dict:
        """
        Analyze raw pixel data for AI generation indicators.
        No file metadata analysis when using this method.
        """
        timer = Timer()

        freq_result = self._frequency.analyze(pixels, width, height, channels)
        noise_result = self._noise.analyze_pixels(pixels, width, height, channels)
        facial_result = self._facial.analyze(pixels, width, height, channels)

        freq_ai = freq_result.get("ai_probability", 0.5)
        noise_ai = noise_result.get("ai_probability", 0.5)
        facial_ai = facial_result.get("ai_probability", 0.5)

        composite_ai = 0.40 * freq_ai + 0.35 * noise_ai + 0.25 * facial_ai
        score = composite_ai * 100
        confidence = self._estimate_confidence(width, height, {}, freq_result, noise_result)
        findings = self._generate_findings({}, freq_result, noise_result, facial_result, score)

        return make_analysis_result(
            detector="DeepfakeImageDetector",
            score=score,
            confidence=confidence,
            findings=findings,
            metadata={
                "image_dimensions": f"{width}x{height}",
                "channels": channels,
                "sub_scores": {
                    "frequency": round(freq_ai * 100, 2),
                    "noise": round(noise_ai * 100, 2),
                    "facial_symmetry": round(facial_ai * 100, 2)
                },
                "analysis_time_ms": round(timer.elapsed_ms(), 2)
            }
        )

    # ─────────────────────────────────────────────────────────────────────────

    def _load_pixels(self, filepath: str) -> Optional[Tuple[List[int], int, int, int]]:
        """
        Load pixel data from image file.
        Returns (pixels, width, height, channels) or None if unsupported.
        """
        # Try PIL first
        try:
            from PIL import Image
            img = Image.open(filepath)
            width, height = img.size
            channels = len(img.getbands())

            if channels >= 3:
                img_rgb = img.convert('RGB')
                raw = list(img_rgb.getdata())
                pixels = [val for pixel in raw for val in pixel]
                return pixels, width, height, 3
            else:
                img_gray = img.convert('L')
                pixels = list(img_gray.getdata())
                return pixels, width, height, 1
        except ImportError:
            pass
        except Exception:
            pass

        # Try PGM/PPM (Netpbm) format — pure Python
        try:
            with open(filepath, 'rb') as f:
                magic = f.read(2)
            if magic == b'P5' or magic == b'P2' or magic == b'P6':
                return self._load_netpbm(filepath)
        except Exception:
            pass

        return None

    def _load_netpbm(self, filepath: str) -> Optional[Tuple[List[int], int, int, int]]:
        """Load Netpbm (PGM/PPM) format images."""
        with open(filepath, 'rb') as f:
            content = f.read()

        magic = content[:2]
        lines = content.split(b'\n')
        idx = 1

        # Skip comments
        while idx < len(lines) and lines[idx].startswith(b'#'):
            idx += 1

        dims = lines[idx].split()
        width, height = int(dims[0]), int(dims[1])
        idx += 1
        maxval = int(lines[idx])
        idx += 1

        # Calculate pixel data offset
        offset = sum(len(lines[i]) + 1 for i in range(idx))

        if magic == b'P5':  # Binary grayscale
            raw = list(content[offset:offset + width * height])
            pixels = [int(p * 255 / maxval) for p in raw] if maxval != 255 else raw
            return pixels, width, height, 1
        elif magic == b'P6':  # Binary RGB
            raw = list(content[offset:offset + width * height * 3])
            return raw, width, height, 3
        elif magic == b'P2':  # ASCII grayscale
            text = content[offset:].decode('ascii', errors='ignore')
            tokens = text.split()
            pixels = [int(t) for t in tokens[:width * height]]
            return pixels, width, height, 1

        return None

    def _estimate_confidence(
        self,
        width: int,
        height: int,
        metadata: Dict,
        freq: Dict,
        noise: Dict
    ) -> float:
        """Estimate detection confidence."""
        base = 50.0

        # Image size: more pixels = better analysis
        total_pixels = width * height
        if total_pixels > 500000:
            base += 20
        elif total_pixels > 100000:
            base += 12
        elif total_pixels > 10000:
            base += 5

        # Strong metadata signals boost confidence
        if metadata.get("has_ai_markers"):
            base += 30

        # Strong frequency signals
        if freq.get("periodic_peak_score", 0) > 0.5:
            base += 10

        return round(clamp(base, 15.0, 95.0), 2)

    def _generate_findings(
        self,
        metadata: Dict,
        freq: Dict,
        noise: Dict,
        facial: Dict,
        score: float
    ) -> List[Dict]:
        """Generate human-readable findings."""
        findings = list(metadata.get("findings", []))

        # Frequency findings
        peak_score = freq.get("periodic_peak_score", 0)
        if peak_score > 0.40:
            findings.append(make_finding(
                "gan_frequency_artifacts",
                f"GAN fingerprint detected in frequency domain (peak score: {peak_score:.3f})",
                "high",
                evidence=(
                    f"Upsampling artifacts: {freq.get('upsampling_artifact_score', 0):.3f}, "
                    f"Spectral uniformity: {freq.get('spectral_uniformity', 0):.3f}"
                ),
                score_contribution=round(peak_score * 30, 2)
            ))
        elif peak_score > 0.20:
            findings.append(make_finding(
                "frequency_anomalies",
                f"Frequency domain anomalies detected (score: {peak_score:.3f})",
                "medium",
                score_contribution=round(peak_score * 20, 2)
            ))

        # Noise findings
        noise_unif = noise.get("noise_uniformity", 0.5)
        if noise_unif > 0.80:
            findings.append(make_finding(
                "uniform_noise_pattern",
                f"Suspiciously uniform noise pattern (uniformity: {noise_unif:.3f})",
                "high",
                evidence="Real photos have variable sensor noise; AI images are often too clean",
                score_contribution=15.0
            ))

        pattern_score = noise.get("periodic_pattern_score", 0)
        if pattern_score > 0.30:
            findings.append(make_finding(
                "periodic_pixel_patterns",
                f"Periodic pixel patterns detected (checkerboard artifact, score: {pattern_score:.3f})",
                "high",
                evidence="Characteristic of GAN upsampling layers",
                score_contribution=20.0
            ))

        # Facial findings
        asym = facial.get("asymmetry_index", 0.2)
        if facial.get("is_suspiciously_symmetric", False):
            findings.append(make_finding(
                "face_too_symmetric",
                f"Face is unusually symmetric (asymmetry index: {asym:.3f})",
                "high",
                evidence=(
                    f"Natural faces: 8-35% asymmetry. "
                    f"AI-generated faces: <5%. "
                    f"Detected: {asym:.1%}"
                ),
                score_contribution=20.0
            ))

        if not findings and score < 30:
            findings.append(make_finding(
                "likely_authentic",
                "No significant AI generation indicators detected",
                "info",
                score_contribution=0
            ))

        return findings
