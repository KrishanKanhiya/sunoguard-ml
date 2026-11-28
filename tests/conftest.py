"""Shared pytest fixtures for synthetic MIMII-like datasets."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf


def write_synthetic_wav(
    path: Path,
    sr: int = 16000,
    duration_s: float = 2.0,
    n_channels: int = 8,
    freq_hz: float = 220.0,
    anomaly_spike: bool = False,
    seed: int = 0,
) -> Path:
    """Write a synthetic multi-channel WAV file mimicking MIMII layout."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    n_samples = int(sr * duration_s)
    t = np.arange(n_samples, dtype=np.float32) / float(sr)

    base = 0.1 * np.sin(2.0 * np.pi * freq_hz * t)
    if anomaly_spike:
        # Inject transient broadband high-frequency fault burst
        mid = n_samples // 2
        burst_len = max(16, n_samples // 10)
        base[mid : mid + burst_len] += 0.6 * np.sin(2.0 * np.pi * 3200.0 * t[:burst_len])

    channels = []
    for ch in range(n_channels):
        noise = rng.normal(0.0, 0.01, size=n_samples).astype(np.float32)
        tone = 0.02 * ch * np.cos(2.0 * np.pi * 60.0 * t)
        channels.append((base + tone + noise).astype(np.float32))
    audio = np.stack(channels, axis=1)
    sf.write(path, audio, sr)
    return path


@pytest.fixture()
def synthetic_mimii_root(tmp_path: Path) -> Path:
    """Create a synthetic MIMII directory tree with normal and abnormal clips."""
    root = tmp_path / "mimii_raw"
    for snr in (0, 6):
        for id_offset, (m_type, m_id) in enumerate((("valve", "id_00"), ("valve", "id_02"))):
            for idx in range(5):
                write_synthetic_wav(
                    root / f"{snr}_dB_{m_type}" / m_type / m_id / "normal" / f"{idx:08d}.wav",
                    sr=16000,
                    duration_s=2.0,
                    n_channels=8,
                    freq_hz=200.0 + idx * 5.0 + snr + id_offset * 40.0,
                    anomaly_spike=False,
                    seed=100 + idx + snr + id_offset * 1000,
                )
            for idx in range(2):
                write_synthetic_wav(
                    root / f"{snr}_dB_{m_type}" / m_type / m_id / "abnormal" / f"{idx:08d}.wav",
                    sr=16000,
                    duration_s=2.0,
                    n_channels=8,
                    freq_hz=200.0 + id_offset * 40.0,
                    anomaly_spike=True,
                    seed=500 + idx + snr + id_offset * 1000,
                )
    return root
