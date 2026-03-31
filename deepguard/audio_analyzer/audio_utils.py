"""
Audio Utilities
===============
Pure-Python WAV file parsing and signal processing utilities.
Uses only the struct and math modules — no numpy or scipy.

Supports: PCM WAV files (8-bit, 16-bit, 32-bit mono/stereo)

Author: Edward Marez
License: MIT
"""

import struct
import math
import os
from typing import Dict, List, Optional, Tuple


class WavFile:
    """Pure-Python WAV file parser using struct module."""

    def __init__(self):
        self.sample_rate: int = 0
        self.num_channels: int = 0
        self.bits_per_sample: int = 0
        self.num_samples: int = 0
        self.duration_seconds: float = 0.0
        self.samples: List[float] = []  # Normalized to [-1.0, 1.0]
        self.filepath: str = ""

    @classmethod
    def from_file(cls, filepath: str) -> 'WavFile':
        """Load and parse a WAV file."""
        wav = cls()
        wav.filepath = filepath
        wav._parse(filepath)
        return wav

    @classmethod
    def from_samples(cls, samples: List[float], sample_rate: int,
                     num_channels: int = 1, bits_per_sample: int = 16) -> 'WavFile':
        """Create WavFile from in-memory sample data."""
        wav = cls()
        wav.samples = samples
        wav.sample_rate = sample_rate
        wav.num_channels = num_channels
        wav.bits_per_sample = bits_per_sample
        wav.num_samples = len(samples)
        wav.duration_seconds = len(samples) / sample_rate if sample_rate > 0 else 0.0
        return wav

    def _parse(self, filepath: str):
        """Parse WAV file from disk."""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"WAV file not found: {filepath}")

        with open(filepath, 'rb') as f:
            # RIFF header
            chunk_id = f.read(4)
            if chunk_id != b'RIFF':
                raise ValueError(f"Not a valid WAV file (missing RIFF header): {filepath}")
            chunk_size = struct.unpack('<I', f.read(4))[0]
            wave_id = f.read(4)
            if wave_id != b'WAVE':
                raise ValueError(f"Not a valid WAV file (missing WAVE identifier): {filepath}")

            # Find and parse fmt chunk
            fmt_found = False
            data_found = False

            while True:
                sub_chunk_id = f.read(4)
                if len(sub_chunk_id) < 4:
                    break
                sub_chunk_size = struct.unpack('<I', f.read(4))[0]

                if sub_chunk_id == b'fmt ':
                    fmt_data = f.read(sub_chunk_size)
                    audio_format = struct.unpack('<H', fmt_data[0:2])[0]
                    self.num_channels = struct.unpack('<H', fmt_data[2:4])[0]
                    self.sample_rate = struct.unpack('<I', fmt_data[4:8])[0]
                    self.bits_per_sample = struct.unpack('<H', fmt_data[14:16])[0]
                    fmt_found = True

                elif sub_chunk_id == b'data':
                    data = f.read(sub_chunk_size)
                    self.samples = self._decode_samples(data)
                    self.num_samples = len(self.samples)
                    data_found = True
                    break
                else:
                    f.seek(sub_chunk_size, 1)  # Skip unknown chunks

            if not fmt_found or not data_found:
                raise ValueError(f"Invalid WAV file structure: {filepath}")

        self.duration_seconds = (
            self.num_samples / (self.sample_rate * self.num_channels)
            if self.sample_rate > 0 else 0.0
        )

    def _decode_samples(self, data: bytes) -> List[float]:
        """Decode raw PCM bytes to normalized float samples [-1.0, 1.0]."""
        samples = []
        if self.bits_per_sample == 8:
            # 8-bit WAV is unsigned
            for byte in data:
                if isinstance(byte, int):
                    samples.append((byte - 128) / 128.0)
                else:
                    samples.append((ord(byte) - 128) / 128.0)
        elif self.bits_per_sample == 16:
            fmt_str = '<' + 'h' * (len(data) // 2)
            raw = struct.unpack(fmt_str, data[:len(data) // 2 * 2])
            samples = [s / 32768.0 for s in raw]
        elif self.bits_per_sample == 32:
            fmt_str = '<' + 'i' * (len(data) // 4)
            raw = struct.unpack(fmt_str, data[:len(data) // 4 * 4])
            samples = [s / 2147483648.0 for s in raw]
        else:
            raise ValueError(f"Unsupported bits per sample: {self.bits_per_sample}")

        # Mix down to mono if stereo
        if self.num_channels == 2:
            samples = [(samples[i] + samples[i+1]) / 2.0
                       for i in range(0, len(samples) - 1, 2)]
        return samples

    def write(self, filepath: str):
        """Write WAV file to disk."""
        num_samples = len(self.samples)
        data_size = num_samples * (self.bits_per_sample // 8)
        file_size = 36 + data_size

        with open(filepath, 'wb') as f:
            # RIFF header
            f.write(b'RIFF')
            f.write(struct.pack('<I', file_size))
            f.write(b'WAVE')
            # fmt chunk
            f.write(b'fmt ')
            f.write(struct.pack('<I', 16))         # chunk size
            f.write(struct.pack('<H', 1))           # PCM format
            f.write(struct.pack('<H', self.num_channels))
            f.write(struct.pack('<I', self.sample_rate))
            byte_rate = self.sample_rate * self.num_channels * (self.bits_per_sample // 8)
            f.write(struct.pack('<I', byte_rate))
            block_align = self.num_channels * (self.bits_per_sample // 8)
            f.write(struct.pack('<H', block_align))
            f.write(struct.pack('<H', self.bits_per_sample))
            # data chunk
            f.write(b'data')
            f.write(struct.pack('<I', data_size))
            # samples
            if self.bits_per_sample == 16:
                for sample in self.samples:
                    clamped = max(-1.0, min(1.0, sample))
                    f.write(struct.pack('<h', int(clamped * 32767)))
            elif self.bits_per_sample == 8:
                for sample in self.samples:
                    clamped = max(-1.0, min(1.0, sample))
                    f.write(struct.pack('B', int((clamped + 1.0) * 127.5)))

    def get_channel(self, channel: int = 0) -> List[float]:
        """Get samples for a specific channel (always mono after parse)."""
        return self.samples

    def get_frame(self, start_sec: float, end_sec: float) -> List[float]:
        """Extract a time frame of samples."""
        start_idx = int(start_sec * self.sample_rate)
        end_idx = int(end_sec * self.sample_rate)
        return self.samples[start_idx:min(end_idx, len(self.samples))]

    @property
    def info(self) -> Dict:
        return {
            "filepath": self.filepath,
            "sample_rate": self.sample_rate,
            "num_channels": self.num_channels,
            "bits_per_sample": self.bits_per_sample,
            "num_samples": self.num_samples,
            "duration_seconds": round(self.duration_seconds, 3)
        }


def generate_sine_wave(
    frequency: float,
    duration: float,
    sample_rate: int = 22050,
    amplitude: float = 0.5
) -> List[float]:
    """Generate a pure sine wave."""
    num_samples = int(duration * sample_rate)
    return [
        amplitude * math.sin(2 * math.pi * frequency * i / sample_rate)
        for i in range(num_samples)
    ]


def generate_natural_speech_simulation(
    duration: float,
    sample_rate: int = 22050,
    fundamental_freq: float = 150.0
) -> List[float]:
    """
    Simulate natural speech with harmonics, pitch variation, and formants.
    Represents what natural human speech looks like in signal form.
    """
    import random
    num_samples = int(duration * sample_rate)
    samples = []

    for i in range(num_samples):
        t = i / sample_rate
        # Pitch varies naturally (micro-variations)
        pitch_variation = 1.0 + 0.05 * math.sin(2 * math.pi * 3 * t)  # ~3Hz vibrato
        pitch_jitter = (random.gauss(0, 0.01))  # random jitter
        f0 = fundamental_freq * (pitch_variation + pitch_jitter)

        # Multiple harmonics (natural voice has rich harmonic structure)
        sample = 0.0
        harmonic_amplitudes = [0.5, 0.3, 0.15, 0.08, 0.05, 0.02]
        for h, amp in enumerate(harmonic_amplitudes, 1):
            sample += amp * math.sin(2 * math.pi * f0 * h * t)

        # Add subtle noise (natural breath noise)
        noise = random.gauss(0, 0.02)
        sample += noise

        # Amplitude modulation (natural prosody)
        envelope = 0.5 + 0.3 * math.sin(2 * math.pi * 0.5 * t)
        samples.append(sample * envelope * 0.3)

    return samples


def generate_synthetic_speech_simulation(
    duration: float,
    sample_rate: int = 22050,
    fundamental_freq: float = 150.0
) -> List[float]:
    """
    Simulate synthetic/deepfake speech with characteristic artifacts.
    Represents what vocoder-processed TTS speech looks like.
    """
    num_samples = int(duration * sample_rate)
    samples = []

    for i in range(num_samples):
        t = i / sample_rate
        # Unnaturally stable pitch (minimal jitter)
        f0 = fundamental_freq * (1.0 + 0.002 * math.sin(2 * math.pi * 2 * t))

        # Fewer harmonics, smoother (vocoder artifact)
        sample = (
            0.5 * math.sin(2 * math.pi * f0 * t) +
            0.25 * math.sin(2 * math.pi * f0 * 2 * t) +
            0.10 * math.sin(2 * math.pi * f0 * 3 * t)
        )

        # Band-limited noise (vocoder residual noise pattern)
        # Periodic pattern at 4kHz (TTS artifact)
        artifact_freq = 4000
        artifact = 0.05 * math.sin(2 * math.pi * artifact_freq * t)
        sample += artifact

        # Very uniform amplitude (TTS normalizes amplitude too well)
        envelope = 0.5 + 0.05 * math.sin(2 * math.pi * 0.5 * t)
        samples.append(sample * envelope * 0.3)

    return samples


def rms_energy(samples: List[float]) -> float:
    """Calculate RMS energy of a signal."""
    if not samples:
        return 0.0
    return math.sqrt(sum(s * s for s in samples) / len(samples))


def zero_crossing_rate(samples: List[float]) -> float:
    """Calculate zero crossing rate of a signal."""
    if len(samples) < 2:
        return 0.0
    crossings = sum(1 for i in range(1, len(samples))
                    if (samples[i] >= 0) != (samples[i-1] >= 0))
    return crossings / len(samples)


def find_silence_regions(
    samples: List[float],
    sample_rate: int,
    threshold: float = 0.02,
    min_silence_ms: float = 100
) -> List[Tuple[float, float]]:
    """
    Find regions of silence in audio.
    Returns list of (start_sec, end_sec) tuples.
    """
    min_samples = int(min_silence_ms * sample_rate / 1000)
    silence_regions = []
    in_silence = False
    silence_start = 0

    for i, sample in enumerate(samples):
        is_silent = abs(sample) < threshold
        if is_silent and not in_silence:
            in_silence = True
            silence_start = i
        elif not is_silent and in_silence:
            in_silence = False
            if i - silence_start >= min_samples:
                silence_regions.append((
                    silence_start / sample_rate,
                    i / sample_rate
                ))

    # Handle silence at end
    if in_silence and len(samples) - silence_start >= min_samples:
        silence_regions.append((
            silence_start / sample_rate,
            len(samples) / sample_rate
        ))

    return silence_regions


def compute_short_time_energy(
    samples: List[float],
    frame_size: int = 512,
    hop_size: int = 256
) -> List[float]:
    """Compute short-time energy for each frame."""
    energies = []
    for i in range(0, len(samples) - frame_size, hop_size):
        frame = samples[i:i + frame_size]
        energy = sum(s * s for s in frame) / frame_size
        energies.append(energy)
    return energies


def apply_window(samples: List[float], window_type: str = 'hann') -> List[float]:
    """Apply windowing function to samples."""
    n = len(samples)
    if window_type == 'hann':
        return [
            samples[i] * (0.5 - 0.5 * math.cos(2 * math.pi * i / (n - 1)))
            for i in range(n)
        ]
    elif window_type == 'hamming':
        return [
            samples[i] * (0.54 - 0.46 * math.cos(2 * math.pi * i / (n - 1)))
            for i in range(n)
        ]
    return samples  # rectangular (no window)
