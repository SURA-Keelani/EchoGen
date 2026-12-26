"""WAV inspection and legacy MFCC extraction for EchoGen.

These descriptors are NOT the acoustic statistics in voice.csv. Never send
them to the tabular model in src.predict or use them to infer a person's gender.
The original audio model's training preprocessing is not yet verified.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np
import pandas as pd
from scipy.io import wavfile


LEGACY_FEATURE_NAMES = (
    *(f"mfcc_{i:02d}" for i in range(1, 19)),
    "spectral_centroid_hz",
    "zero_crossing_rate",
)


@dataclass(frozen=True)
class AudioSample:
    """A mono waveform, retaining the source sample rate and channel count."""

    samples: np.ndarray
    sample_rate: int
    channels: int


def load_wav(source: str | Path | BinaryIO) -> AudioSample:
    """Decode WAV audio into finite floating-point mono samples."""
    if isinstance(source, (str, Path)):
        source = Path(source)
        if source.suffix.lower() != ".wav":
            raise ValueError("Only WAV files are supported.")
        if not source.is_file():
            raise FileNotFoundError(source)

    sample_rate, raw = wavfile.read(source)
    if sample_rate <= 0 or raw.size == 0 or raw.ndim not in (1, 2):
        raise ValueError("The WAV contains no valid audio samples.")

    channels = 1 if raw.ndim == 1 else raw.shape[1]
    if channels < 1:
        raise ValueError("The WAV contains no audio channels.")

    if np.issubdtype(raw.dtype, np.unsignedinteger):
        midpoint = (np.iinfo(raw.dtype).max + 1) / 2
        normalized = (raw.astype(np.float64) - midpoint) / midpoint
    elif np.issubdtype(raw.dtype, np.signedinteger):
        normalized = raw.astype(np.float64) / abs(np.iinfo(raw.dtype).min)
    elif np.issubdtype(raw.dtype, np.floating):
        normalized = raw.astype(np.float64)
    else:
        raise ValueError(f"Unsupported WAV sample type: {raw.dtype}")

    if not np.isfinite(normalized).all():
        raise ValueError("WAV contains non-finite samples.")
    mono = normalized if raw.ndim == 1 else normalized.mean(axis=1)
    return AudioSample(mono.astype(np.float32), int(sample_rate), int(channels))


def describe_audio(audio: AudioSample) -> dict:
    """Return technical signal statistics; no demographic inference."""
    samples = audio.samples.astype(np.float64)
    return {
        "sample_rate_hz": audio.sample_rate,
        "source_channels": audio.channels,
        "duration_seconds": len(samples) / audio.sample_rate,
        "peak_amplitude": float(np.max(np.abs(samples))),
        "rms_amplitude": float(np.sqrt(np.mean(samples ** 2))),
    }


def extract_legacy_features(audio: AudioSample) -> pd.DataFrame:
    """Reproduce the descriptor types used by the original WAV interface.

    Preserve the original sample rate and 18 MFCCs. Compatibility with the
    original trained audio model is unverified. This is analysis only.
    """
    if len(audio.samples) < 2048 or not np.any(audio.samples):
        raise ValueError("Audio is too short or silent for legacy feature extraction.")

    import librosa

    y, sr = audio.samples, audio.sample_rate
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=18).mean(axis=1)
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr).mean()
    zero_crossing = librosa.feature.zero_crossing_rate(y=y).mean()
    values = np.concatenate([mfcc, [centroid, zero_crossing]])
    if values.shape != (20,) or not np.isfinite(values).all():
        raise ValueError("Could not extract 20 finite legacy descriptors.")

    return pd.DataFrame([values], columns=LEGACY_FEATURE_NAMES)
