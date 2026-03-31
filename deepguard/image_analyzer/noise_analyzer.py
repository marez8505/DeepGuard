"""
Noise Pattern Analyzer
======================
Analyzes pixel-level noise patterns for AI-generation detection.

Real photographs have consistent, camera-specific sensor noise patterns
(Photo Response Non-Uniformity — PRNU). AI-generated images either:
- Have absent noise (too clean — GAN/diffusion artifacts)
- Have inconsistent noise patterns (different in different regions)
- Show characteristic upsampling artifacts

Author: Edward Marez
License: MIT
"""

import math
from typing import Dict, List, Optional, Tuple
from deepguard.utils import mean, std_dev, clamp, entropy


class NoiseAnalyzer:
    """
    Analyzes noise patterns in pixel data for AI-generation indicators.

    Works with raw pixel data (grayscale or RGB as flat list).
    PIL is optional — if available, provides enhanced analysis.
    """

    def analyze_pixels(
        self,
        pixels: List[int],
        width: int,
        height: int,
        channels: int = 1
    ) -> Dict:
        """
        Analyze noise patterns in raw pixel data.

        Args:
            pixels: Flat list of pixel values (0-255)
            width: Image width in pixels
            height: Image height in pixels
            channels: Number of color channels (1=grayscale, 3=RGB)

        Returns:
            Analysis result dict with ai_probability and findings
        """
        if not pixels or width * height == 0:
            return self._no_data()

        # Extract grayscale channel for noise analysis
        if channels == 3:
            gray = [
                int(0.299 * pixels[i*3] + 0.587 * pixels[i*3+1] + 0.114 * pixels[i*3+2])
                for i in range(width * height)
                if i * 3 + 2 < len(pixels)
            ]
        else:
            gray = pixels[:width * height]

        if not gray:
            return self._no_data()

        # Compute noise metrics
        local_noise = self._compute_local_noise(gray, width, height)
        global_stats = self._compute_global_statistics(gray)
        pattern_score = self._detect_periodic_patterns(gray, width)
        smoothness = self._compute_smoothness(gray, width, height)

        ai_prob = self._compute_ai_probability(
            local_noise, global_stats, pattern_score, smoothness
        )

        return {
            "ai_probability": round(ai_prob, 4),
            "local_noise_variance": round(local_noise["mean_variance"], 4),
            "noise_uniformity": round(local_noise["uniformity"], 4),
            "global_std": round(global_stats["std"], 4),
            "dynamic_range": global_stats["dynamic_range"],
            "periodic_pattern_score": round(pattern_score, 4),
            "smoothness_score": round(smoothness, 4),
            "pixel_count": width * height
        }

    def analyze_file(self, filepath: str) -> Dict:
        """Analyze image file — uses PIL if available, falls back to PGM/PPM parser."""
        try:
            from PIL import Image
            return self._analyze_pil(filepath)
        except ImportError:
            return self._analyze_raw(filepath)

    def _analyze_pil(self, filepath: str) -> Dict:
        """Analyze using PIL for format flexibility."""
        try:
            from PIL import Image
            img = Image.open(filepath)
            width, height = img.size
            channels = len(img.getbands())

            if channels >= 3:
                img_gray = img.convert('L')
                gray = list(img_gray.getdata())
                if channels == 3:
                    pixels = list(img.getdata())
                    flat_pixels = [val for pixel in pixels for val in (pixel if isinstance(pixel, tuple) else (pixel,))]
                else:
                    flat_pixels = gray
            else:
                gray = list(img.convert('L').getdata())
                flat_pixels = gray
                channels = 1

            result = self.analyze_pixels(flat_pixels, width, height, channels)
            result["source"] = "pil"
            result["original_mode"] = img.mode
            return result
        except Exception as e:
            return self._analyze_raw(filepath)

    def _analyze_raw(self, filepath: str) -> Dict:
        """Parse PGM/PPM (Netpbm) format — pure Python fallback."""
        try:
            with open(filepath, 'rb') as f:
                content = f.read()

            # Try to detect format
            if content[:2] == b'P5':  # Binary PGM
                return self._parse_pgm_binary(content)
            elif content[:2] == b'P6':  # Binary PPM
                return self._parse_ppm_binary(content)
            elif content[:2] == b'P2':  # ASCII PGM
                return self._parse_pgm_ascii(content)
            else:
                # Try basic JPEG luma extraction
                return self._analyze_jpeg_dct(content)
        except Exception as e:
            return {"ai_probability": 0.5, "error": str(e)}

    def _parse_pgm_binary(self, content: bytes) -> Dict:
        """Parse binary PGM (P5) format."""
        lines = content.split(b'\n')
        idx = 0
        # Skip magic number
        idx += 1
        # Skip comments
        while idx < len(lines) and lines[idx].startswith(b'#'):
            idx += 1
        # Read dimensions
        dims = lines[idx].split()
        width, height = int(dims[0]), int(dims[1])
        idx += 1
        maxval = int(lines[idx])
        idx += 1
        # Calculate offset to pixel data
        offset = sum(len(lines[i]) + 1 for i in range(idx))
        pixels = list(content[offset:offset + width * height])
        return self.analyze_pixels(pixels, width, height, 1)

    def _parse_ppm_binary(self, content: bytes) -> Dict:
        """Parse binary PPM (P6) format."""
        lines = content.split(b'\n')
        idx = 1
        while idx < len(lines) and lines[idx].startswith(b'#'):
            idx += 1
        dims = lines[idx].split()
        width, height = int(dims[0]), int(dims[1])
        idx += 1
        idx += 1  # skip maxval
        offset = sum(len(lines[i]) + 1 for i in range(idx))
        pixels = list(content[offset:offset + width * height * 3])
        return self.analyze_pixels(pixels, width, height, 3)

    def _parse_pgm_ascii(self, content: bytes) -> Dict:
        """Parse ASCII PGM (P2) format."""
        text = content.decode('ascii', errors='ignore')
        tokens = text.split()
        idx = 1  # skip P2
        while tokens[idx].startswith('#'):
            idx += 1
        width, height = int(tokens[idx]), int(tokens[idx+1])
        maxval = int(tokens[idx+2])
        pixels = [int(t) for t in tokens[idx+3:idx+3+width*height]]
        # Normalize to 0-255 if needed
        if maxval != 255:
            pixels = [int(p * 255 / maxval) for p in pixels]
        return self.analyze_pixels(pixels, width, height, 1)

    def _analyze_jpeg_dct(self, content: bytes) -> Dict:
        """Basic JPEG analysis without PIL — works on header structure."""
        # Without PIL, we can only do limited analysis on JPEG
        return {
            "ai_probability": 0.5,
            "error": "PIL required for JPEG noise analysis. Install Pillow.",
            "local_noise_variance": 0.0,
            "noise_uniformity": 0.5,
            "global_std": 0.0
        }

    # ─────────────────────────────────────────────────────────────────────────
    # Noise Metrics
    # ─────────────────────────────────────────────────────────────────────────

    def _compute_local_noise(
        self,
        gray: List[int],
        width: int,
        height: int,
        block_size: int = 16
    ) -> Dict:
        """
        Compute local noise variance across blocks.
        AI images have very uniform or very low noise across regions.
        """
        if width < block_size or height < block_size:
            return {"mean_variance": 0.0, "std_variance": 0.0, "uniformity": 0.5}

        block_variances = []

        for by in range(0, height - block_size, block_size):
            for bx in range(0, width - block_size, block_size):
                block = []
                for py in range(by, by + block_size):
                    for px in range(bx, bx + block_size):
                        idx = py * width + px
                        if idx < len(gray):
                            block.append(gray[idx])

                if len(block) >= 4:
                    block_mean = mean(block)
                    block_var = sum((v - block_mean) ** 2 for v in block) / len(block)
                    block_variances.append(block_var)

        if not block_variances:
            return {"mean_variance": 0.0, "std_variance": 0.0, "uniformity": 0.5}

        mean_var = mean(block_variances)
        std_var = std_dev(block_variances)
        # Uniformity: low std relative to mean = uniform noise = AI signal
        cov = std_var / (mean_var + 1e-6)
        uniformity = 1.0 / (1.0 + cov)

        return {
            "mean_variance": mean_var,
            "std_variance": std_var,
            "coefficient_of_variation": cov,
            "uniformity": uniformity,
            "num_blocks": len(block_variances)
        }

    def _compute_global_statistics(self, gray: List[int]) -> Dict:
        """Compute global pixel statistics."""
        if not gray:
            return {"mean": 128.0, "std": 0.0, "dynamic_range": 0}

        gray_mean = mean(gray)
        gray_std = std_dev(gray)
        dynamic_range = max(gray) - min(gray)

        # Histogram entropy (measure of pixel value distribution)
        histogram = [0] * 256
        for v in gray:
            if 0 <= v < 256:
                histogram[v] += 1

        total = len(gray)
        probs = [h / total for h in histogram if h > 0]
        hist_entropy = entropy(probs)

        return {
            "mean": round(gray_mean, 2),
            "std": round(gray_std, 4),
            "dynamic_range": dynamic_range,
            "histogram_entropy": round(hist_entropy, 4)
        }

    def _detect_periodic_patterns(self, gray: List[int], width: int) -> float:
        """
        Detect periodic pixel patterns in rows (GAN artifact detection).
        GANs sometimes produce periodic checkerboard patterns.
        Returns score 0.0 (no pattern) to 1.0 (strong periodic pattern).
        """
        if width < 16 or len(gray) < width * 4:
            return 0.0

        # Analyze first few rows
        row_scores = []
        for row_idx in range(min(8, len(gray) // width)):
            row = gray[row_idx * width:(row_idx + 1) * width]
            if len(row) < 8:
                continue

            # Check for 2-pixel periodicity (checkerboard)
            even_pixels = row[::2]
            odd_pixels = row[1::2]
            mean_even = mean(even_pixels)
            mean_odd = mean(odd_pixels)

            if mean_even + mean_odd > 0:
                periodicity = abs(mean_even - mean_odd) / (mean_even + mean_odd + 1e-6)
                row_scores.append(periodicity)

        return mean(row_scores) if row_scores else 0.0

    def _compute_smoothness(
        self,
        gray: List[int],
        width: int,
        height: int
    ) -> float:
        """
        Compute image smoothness via horizontal gradient magnitude.
        AI images (especially upscaled) are often too smooth in some regions.
        Returns 0.0 (very rough) to 1.0 (very smooth).
        """
        if len(gray) < width * 2:
            return 0.5

        gradient_mags = []
        for i in range(min(width * height, len(gray)) - 1):
            if (i + 1) % width == 0:  # Skip row boundaries
                continue
            grad = abs(int(gray[i+1]) - int(gray[i]))
            gradient_mags.append(grad)

        if not gradient_mags:
            return 0.5

        mean_grad = mean(gradient_mags)
        # High mean gradient = rough image; low = smooth
        # Normalize: 0 gradient → 1.0 smoothness, 64 gradient → ~0 smoothness
        return max(0.0, 1.0 - mean_grad / 64.0)

    # ─────────────────────────────────────────────────────────────────────────
    # AI Probability
    # ─────────────────────────────────────────────────────────────────────────

    def _compute_ai_probability(
        self,
        local_noise: Dict,
        global_stats: Dict,
        pattern_score: float,
        smoothness: float
    ) -> float:
        """Compute AI probability from noise metrics."""
        signals = []
        weights = []

        # Noise uniformity: AI = very uniform
        noise_uniformity = local_noise.get("uniformity", 0.5)
        signals.append(noise_uniformity * 0.9)  # Scale: high uniformity = high AI
        weights.append(0.35)

        # Very low noise variance: AI images can be too clean
        mean_var = local_noise.get("mean_variance", 50)
        if mean_var < 5:
            signals.append(0.75)  # Very low noise
        elif mean_var < 15:
            signals.append(0.55)
        elif mean_var > 100:
            signals.append(0.20)  # High variance = natural photo
        else:
            signals.append(0.40)
        weights.append(0.25)

        # Periodic patterns
        signals.append(clamp(pattern_score * 3, 0, 1))
        weights.append(0.20)

        # Smoothness: AI can be too smooth
        if smoothness > 0.85:
            signals.append(0.65)
        elif smoothness > 0.70:
            signals.append(0.45)
        else:
            signals.append(0.25)
        weights.append(0.20)

        total_weight = sum(weights) or 1.0
        return clamp(sum(s * w for s, w in zip(signals, weights)) / total_weight)

    def _no_data(self) -> Dict:
        return {
            "ai_probability": 0.5,
            "local_noise_variance": 0.0,
            "noise_uniformity": 0.5,
            "global_std": 0.0,
            "dynamic_range": 0,
            "periodic_pattern_score": 0.0,
            "smoothness_score": 0.5,
            "pixel_count": 0,
            "error": "no_pixel_data"
        }
