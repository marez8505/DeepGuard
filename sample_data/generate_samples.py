"""
Sample Data Generator
=====================
Generates sample audio and image test data for DeepGuard demonstrations.
Produces WAV files and PGM images that can be analyzed by DeepGuard.

Usage:
    python sample_data/generate_samples.py

Author: Edward Marez
License: MIT
"""

import os
import sys
import math
import random
import struct

# Add parent to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))


# ─────────────────────────────────────────────────────────────────────────────
# Audio Sample Generation
# ─────────────────────────────────────────────────────────────────────────────

def write_wav(filepath, samples, sample_rate=22050, bits=16):
    """Write samples to WAV file."""
    num_samples = len(samples)
    data_size = num_samples * (bits // 8)
    file_size = 36 + data_size

    with open(filepath, 'wb') as f:
        f.write(b'RIFF')
        f.write(struct.pack('<I', file_size))
        f.write(b'WAVE')
        f.write(b'fmt ')
        f.write(struct.pack('<I', 16))
        f.write(struct.pack('<H', 1))   # PCM
        f.write(struct.pack('<H', 1))   # mono
        f.write(struct.pack('<I', sample_rate))
        byte_rate = sample_rate * 1 * (bits // 8)
        f.write(struct.pack('<I', byte_rate))
        block_align = 1 * (bits // 8)
        f.write(struct.pack('<H', block_align))
        f.write(struct.pack('<H', bits))
        f.write(b'data')
        f.write(struct.pack('<I', data_size))
        for s in samples:
            clamped = max(-1.0, min(1.0, s))
            f.write(struct.pack('<h', int(clamped * 32767)))


def generate_natural_voice(duration=3.0, sample_rate=22050, seed=42):
    """Generate simulated natural human voice with appropriate variation."""
    random.seed(seed)
    n = int(duration * sample_rate)
    samples = []

    for i in range(n):
        t = i / sample_rate
        # Fundamental with pitch variation
        pitch_mod = 1.0 + 0.04 * math.sin(2 * math.pi * 2.3 * t)  # Natural vibrato
        pitch_jitter = random.gauss(0, 0.008)  # Random micro-variation
        f0 = 140 * (pitch_mod + pitch_jitter)

        # Rich harmonic structure
        sample = (
            0.45 * math.sin(2 * math.pi * f0 * t) +
            0.25 * math.sin(2 * math.pi * f0 * 2 * t) +
            0.12 * math.sin(2 * math.pi * f0 * 3 * t) +
            0.07 * math.sin(2 * math.pi * f0 * 4 * t) +
            0.04 * math.sin(2 * math.pi * f0 * 5 * t) +
            0.02 * math.sin(2 * math.pi * f0 * 6 * t)
        )

        # Natural breath noise
        noise = random.gauss(0, 0.025)
        sample += noise

        # Natural prosody — variable amplitude
        prosody = 0.5 + 0.35 * math.sin(2 * math.pi * 0.4 * t) + 0.1 * math.sin(2 * math.pi * 1.2 * t)

        # Silence gaps at natural intervals
        word_boundary = (int(t * 3) % 4 == 3 and (i % int(sample_rate * 0.33)) < int(sample_rate * 0.06))
        if word_boundary:
            prosody *= 0.05

        samples.append(sample * prosody * 0.3)

    return samples


def generate_synthetic_tts(duration=3.0, sample_rate=22050, seed=42):
    """Generate simulated TTS/deepfake voice with characteristic artifacts."""
    random.seed(seed)
    n = int(duration * sample_rate)
    samples = []

    for i in range(n):
        t = i / sample_rate
        # Unnaturally stable pitch
        f0 = 145 * (1.0 + 0.002 * math.sin(2 * math.pi * 1.8 * t))

        # Fewer harmonics, cleaner (vocoder effect)
        sample = (
            0.5 * math.sin(2 * math.pi * f0 * t) +
            0.22 * math.sin(2 * math.pi * f0 * 2 * t) +
            0.08 * math.sin(2 * math.pi * f0 * 3 * t)
        )

        # TTS artifact: spectral peak at ~4kHz (vocoder residual)
        artifact = 0.04 * math.sin(2 * math.pi * 4000 * t)
        sample += artifact

        # Very uniform amplitude (TTS normalizes too well)
        prosody = 0.5 + 0.04 * math.sin(2 * math.pi * 0.4 * t)

        # Regular silence gaps (unnaturally consistent)
        if int(t * 3) % 4 == 3:
            prosody *= 0.05

        samples.append(sample * prosody * 0.3)

    return samples


# ─────────────────────────────────────────────────────────────────────────────
# Image Sample Generation (PGM format)
# ─────────────────────────────────────────────────────────────────────────────

def write_pgm(filepath, pixels, width, height):
    """Write grayscale image in PGM format."""
    with open(filepath, 'wb') as f:
        f.write(f'P5\n{width} {height}\n255\n'.encode())
        f.write(bytes(max(0, min(255, int(p))) for p in pixels))


def write_ppm(filepath, pixels_rgb, width, height):
    """Write RGB image in PPM format (flat R,G,B list)."""
    with open(filepath, 'wb') as f:
        f.write(f'P6\n{width} {height}\n255\n'.encode())
        f.write(bytes(max(0, min(255, int(p))) for p in pixels_rgb))


def generate_natural_photo(width=128, height=128, seed=42):
    """
    Generate a simulated natural photograph.
    Features: natural noise, varying gradients, no periodic patterns.
    """
    random.seed(seed)
    pixels_rgb = []

    for y in range(height):
        for x in range(width):
            # Natural gradient + texture
            base_r = int(120 + 60 * math.sin(x / width * math.pi) * math.cos(y / height * math.pi))
            base_g = int(90 + 40 * math.cos(x / width * math.pi * 1.3))
            base_b = int(140 + 50 * math.sin((x + y) / (width + height) * math.pi * 2))

            # Sensor noise (Gaussian)
            noise_r = int(random.gauss(0, 8))
            noise_g = int(random.gauss(0, 8))
            noise_b = int(random.gauss(0, 8))

            # Local texture variation
            texture = int(10 * math.sin(x * 0.5) * math.cos(y * 0.7))

            r = max(0, min(255, base_r + noise_r + texture))
            g = max(0, min(255, base_g + noise_g + texture))
            b = max(0, min(255, base_b + noise_b + texture))

            pixels_rgb.extend([r, g, b])

    return pixels_rgb


def generate_ai_face_image(width=128, height=128, seed=42):
    """
    Generate a simulated AI-generated face with synthetic artifacts:
    - Too symmetric
    - Periodic patterns from GAN upsampling
    - Unusual noise characteristics
    """
    random.seed(seed)
    pixels_rgb = []

    for y in range(height):
        for x in range(width):
            # Unnaturally symmetric face pattern
            cx, cy = width // 2, height // 2
            dx = abs(x - cx)
            dy = abs(y - cy)
            r_dist = math.sqrt(dx * dx + dy * dy)

            # Skin tone gradient (symmetric)
            base_r = int(200 - r_dist * 0.8)
            base_g = int(165 - r_dist * 0.6)
            base_b = int(140 - r_dist * 0.5)

            # GAN checkerboard artifact
            artifact = int(15 * ((x + y) % 2))

            # Very minimal noise (AI images are too clean)
            noise = int(random.gauss(0, 2))

            # Periodic horizontal pattern (transposed conv artifact)
            periodic = int(8 * math.sin(x * math.pi / 4))

            r = max(0, min(255, base_r + artifact + noise + periodic))
            g = max(0, min(255, base_g + artifact // 2 + noise))
            b = max(0, min(255, base_b + noise))

            pixels_rgb.extend([r, g, b])

    return pixels_rgb


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("Generating DeepGuard sample data...\n")

    # Audio samples
    print("Generating audio samples...")
    nat_wav = os.path.join(OUTPUT_DIR, "natural_voice.wav")
    syn_wav = os.path.join(OUTPUT_DIR, "synthetic_tts.wav")

    write_wav(nat_wav, generate_natural_voice(duration=3.0), sample_rate=22050)
    print(f"  ✓ Natural voice:    {nat_wav}")

    write_wav(syn_wav, generate_synthetic_tts(duration=3.0), sample_rate=22050)
    print(f"  ✓ Synthetic TTS:    {syn_wav}")

    # Image samples
    print("\nGenerating image samples...")
    nat_img = os.path.join(OUTPUT_DIR, "natural_photo.ppm")
    ai_img = os.path.join(OUTPUT_DIR, "ai_generated_face.ppm")

    write_ppm(nat_img, generate_natural_photo(128, 128), 128, 128)
    print(f"  ✓ Natural photo:    {nat_img}")

    write_ppm(ai_img, generate_ai_face_image(128, 128), 128, 128)
    print(f"  ✓ AI-generated face: {ai_img}")

    print("\n✓ All sample data generated successfully!")
    print("\nNow analyze with DeepGuard:")
    print(f"  python -m deepguard analyze-audio --input {syn_wav}")
    print(f"  python -m deepguard analyze-image --input {ai_img}")
    print(f"  python -m deepguard analyze-profile --input {os.path.join(OUTPUT_DIR, 'sample_profile.json')}")


if __name__ == "__main__":
    main()
