"""
Facial Analyzer
===============
Analyzes facial symmetry and proportions for AI-generation indicators.

AI-generated faces (GANs, diffusion models) tend to be:
- Unnaturally symmetric — real faces have natural asymmetry
- Too perfectly proportioned (following golden ratio too closely)
- Missing micro-imperfections (moles, wrinkles, pores)

This analyzer works with face region pixel data.
For best results, pass the detected face region rather than full image.

Author: Edward Marez
License: MIT
"""

import math
from typing import Dict, List, Optional, Tuple
from deepguard.utils import mean, std_dev, clamp


class FacialAnalyzer:
    """
    Analyzes facial symmetry and proportions.

    Note: Full facial landmark detection requires ML libraries (dlib, MediaPipe).
    This pure-Python analyzer uses pixel-level symmetry analysis on the
    provided image region without landmark detection.
    """

    # Natural human face asymmetry range
    NATURAL_ASYMMETRY_MIN = 0.08  # 8% asymmetry is normal
    NATURAL_ASYMMETRY_MAX = 0.35  # Beyond 35% is unusual
    AI_FACE_SYMMETRY_MAX = 0.05   # AI faces typically < 5% asymmetry

    def analyze(
        self,
        pixels: List[int],
        width: int,
        height: int,
        channels: int = 1
    ) -> Dict:
        """
        Analyze face region for symmetry and AI generation indicators.

        Args:
            pixels: Pixel data of the face region
            width, height: Face region dimensions
            channels: Color channels

        Returns:
            Dict with symmetry analysis and ai_probability
        """
        if not pixels or width < 16 or height < 16:
            return self._no_data()

        # Convert to grayscale
        if channels == 3:
            gray = [
                int(0.299 * pixels[i*3] + 0.587 * pixels[i*3+1] + 0.114 * pixels[i*3+2])
                for i in range(min(width * height, len(pixels) // 3))
            ]
        else:
            gray = pixels[:width * height]

        symmetry_result = self._compute_bilateral_symmetry(gray, width, height)
        proportion_result = self._analyze_proportions(gray, width, height)
        texture_result = self._analyze_texture_uniformity(gray, width, height)
        edge_result = self._analyze_edge_patterns(gray, width, height)

        ai_prob = self._compute_ai_probability(
            symmetry_result, proportion_result, texture_result, edge_result
        )

        return {
            "ai_probability": round(ai_prob, 4),
            "symmetry_score": round(symmetry_result["symmetry_score"], 4),
            "asymmetry_index": round(symmetry_result["asymmetry_index"], 4),
            "is_suspiciously_symmetric": symmetry_result["is_suspicious"],
            "proportion_naturalness": round(proportion_result["naturalness"], 4),
            "texture_uniformity": round(texture_result["uniformity"], 4),
            "edge_sharpness_uniformity": round(edge_result["uniformity"], 4)
        }

    # ─────────────────────────────────────────────────────────────────────────

    def _compute_bilateral_symmetry(
        self,
        gray: List[int],
        width: int,
        height: int
    ) -> Dict:
        """
        Compute bilateral (left-right) facial symmetry.
        AI faces have unnaturally high symmetry.
        """
        if width < 8:
            return {"symmetry_score": 0.5, "asymmetry_index": 0.2, "is_suspicious": False}

        mid = width // 2
        differences = []

        # Compare left and right halves, row by row
        sample_rows = list(range(height // 4, 3 * height // 4, max(1, height // 20)))
        for row in sample_rows:
            row_start = row * width
            for i in range(mid):
                left_idx = row_start + (mid - 1 - i)
                right_idx = row_start + (mid + i)
                if left_idx < len(gray) and right_idx < len(gray):
                    diff = abs(int(gray[left_idx]) - int(gray[right_idx]))
                    differences.append(diff)

        if not differences:
            return {"symmetry_score": 0.5, "asymmetry_index": 0.2, "is_suspicious": False}

        mean_diff = mean(differences)
        # Normalize by pixel range
        asymmetry_index = mean_diff / 255.0
        symmetry_score = 1.0 - asymmetry_index

        # High symmetry (low asymmetry) = suspicious for AI
        is_suspicious = asymmetry_index < self.AI_FACE_SYMMETRY_MAX

        return {
            "symmetry_score": symmetry_score,
            "asymmetry_index": asymmetry_index,
            "mean_diff": mean_diff,
            "is_suspicious": is_suspicious,
            "diff_std": std_dev(differences) / 255.0
        }

    def _analyze_proportions(
        self,
        gray: List[int],
        width: int,
        height: int
    ) -> Dict:
        """
        Analyze face proportions using simplified vertical thirds analysis.
        Real faces follow rough proportional rules but with natural variation;
        AI faces can be too perfectly proportioned.
        """
        if height < 16:
            return {"naturalness": 0.5, "proportion_deviation": 0.0}

        # Divide into thirds vertically and compute intensity distribution
        third = height // 3
        regions = []
        for t in range(3):
            start = t * third
            end = (t + 1) * third
            region_pixels = gray[start * width:end * width]
            if region_pixels:
                regions.append(mean(region_pixels))

        if len(regions) < 3:
            return {"naturalness": 0.5, "proportion_deviation": 0.0}

        # In a face: top third (forehead/eyes) and bottom third (lower face)
        # should differ from middle third (nose region)
        # Natural faces show specific intensity patterns
        top_mid_diff = abs(regions[0] - regions[1]) / 255.0
        mid_bot_diff = abs(regions[1] - regions[2]) / 255.0

        # Natural faces: both differences should be noticeable
        naturalness = (
            clamp(top_mid_diff * 5, 0, 1) * 0.5 +
            clamp(mid_bot_diff * 5, 0, 1) * 0.5
        )

        return {
            "naturalness": naturalness,
            "region_means": [round(r, 2) for r in regions],
            "top_mid_contrast": round(top_mid_diff, 4),
            "mid_bot_contrast": round(mid_bot_diff, 4)
        }

    def _analyze_texture_uniformity(
        self,
        gray: List[int],
        width: int,
        height: int,
        block_size: int = 8
    ) -> Dict:
        """
        Analyze texture uniformity. AI faces can have unnaturally smooth
        skin texture in some regions while having artifacts in others.
        """
        if width < block_size * 2 or height < block_size * 2:
            return {"uniformity": 0.5, "texture_cov": 0.0}

        block_std_values = []
        for by in range(0, height - block_size, block_size):
            for bx in range(0, width - block_size, block_size):
                block = []
                for py in range(by, by + block_size):
                    for px in range(bx, bx + block_size):
                        idx = py * width + px
                        if idx < len(gray):
                            block.append(gray[idx])
                if len(block) >= 4:
                    block_std_values.append(std_dev(block))

        if not block_std_values:
            return {"uniformity": 0.5, "texture_cov": 0.0}

        texture_mean = mean(block_std_values)
        texture_std = std_dev(block_std_values)
        texture_cov = texture_std / (texture_mean + 1e-6)

        # Low CoV = uniform texture = can indicate AI (or smooth skin)
        uniformity = 1.0 / (1.0 + texture_cov)

        return {
            "uniformity": uniformity,
            "texture_cov": round(texture_cov, 4),
            "mean_local_std": round(texture_mean, 4),
            "num_blocks": len(block_std_values)
        }

    def _analyze_edge_patterns(
        self,
        gray: List[int],
        width: int,
        height: int
    ) -> Dict:
        """
        Analyze edge (gradient) patterns. AI-generated faces often have
        unusually sharp or unusually smooth edges in atypical places.
        """
        if len(gray) < width * 2:
            return {"uniformity": 0.5, "mean_edge_strength": 0.0}

        edge_strengths = []
        for i in range(width, len(gray) - width):
            if i % width == 0 or i % width == width - 1:
                continue
            # Approximate Sobel-like gradient
            gx = int(gray[i+1]) - int(gray[i-1])
            gy = int(gray[i+width]) - int(gray[i-width])
            edge_strength = math.sqrt(gx * gx + gy * gy)
            edge_strengths.append(edge_strength)

        if not edge_strengths:
            return {"uniformity": 0.5, "mean_edge_strength": 0.0}

        edge_mean = mean(edge_strengths)
        edge_std = std_dev(edge_strengths)
        edge_cov = edge_std / (edge_mean + 1e-6)

        # Uniform edge strength across face = AI indicator
        uniformity = 1.0 / (1.0 + edge_cov * 0.5)

        return {
            "uniformity": uniformity,
            "mean_edge_strength": round(edge_mean, 2),
            "edge_std": round(edge_std, 2),
            "edge_cov": round(edge_cov, 4)
        }

    # ─────────────────────────────────────────────────────────────────────────

    def _compute_ai_probability(
        self,
        symmetry: Dict,
        proportions: Dict,
        texture: Dict,
        edges: Dict
    ) -> float:
        """Compute AI probability from facial analysis."""
        signals = []
        weights = []

        # Symmetry (primary signal for faces)
        asym = symmetry.get("asymmetry_index", 0.2)
        if asym < self.AI_FACE_SYMMETRY_MAX:
            signals.append(0.85)  # Suspiciously symmetric
        elif asym < self.NATURAL_ASYMMETRY_MIN:
            signals.append(0.65)  # Too symmetric for natural face
        elif asym < self.NATURAL_ASYMMETRY_MAX:
            signals.append(0.25)  # Natural asymmetry range
        else:
            signals.append(0.15)  # High asymmetry = definitely not AI typical
        weights.append(0.40)

        # Proportion naturalness
        naturalness = proportions.get("naturalness", 0.5)
        if naturalness < 0.20:
            signals.append(0.65)  # Unnatural proportions
        elif naturalness > 0.60:
            signals.append(0.25)  # Natural
        else:
            signals.append(0.45)
        weights.append(0.20)

        # Texture uniformity
        tex_unif = texture.get("uniformity", 0.5)
        if tex_unif > 0.85:
            signals.append(0.70)  # Suspiciously uniform texture
        elif tex_unif > 0.70:
            signals.append(0.50)
        else:
            signals.append(0.25)
        weights.append(0.20)

        # Edge uniformity
        edge_unif = edges.get("uniformity", 0.5)
        if edge_unif > 0.85:
            signals.append(0.60)
        elif edge_unif > 0.70:
            signals.append(0.45)
        else:
            signals.append(0.25)
        weights.append(0.20)

        total_weight = sum(weights) or 1.0
        return clamp(sum(s * w for s, w in zip(signals, weights)) / total_weight)

    def _no_data(self) -> Dict:
        return {
            "ai_probability": 0.5,
            "symmetry_score": 0.5,
            "asymmetry_index": 0.2,
            "is_suspiciously_symmetric": False,
            "proportion_naturalness": 0.5,
            "texture_uniformity": 0.5,
            "edge_sharpness_uniformity": 0.5,
            "error": "insufficient_data"
        }
