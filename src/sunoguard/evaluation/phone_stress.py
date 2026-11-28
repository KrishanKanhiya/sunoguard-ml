"""Simulated smartphone-domain degradations for robustness stress testing."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfilt

from sunoguard.config import PhoneStressConfig


def apply_phone_degradations(
    waveform: np.ndarray,
    sample_rate: int,
    cfg: PhoneStressConfig,
    seed: int = 42,
) -> np.ndarray:
    """Apply simulated smartphone microphone & recording degradations to mono waveform.

    Pipeline:
      1. Telephony/MEMS-mic bandpass filter (e.g. 300-3400 Hz)
      2. AGC-like soft RMS normalization
      3. Ambient noise addition at configured SNR
      4. Hard/soft peak clipping at clip_threshold
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(waveform, dtype=np.float32).copy()
    if y.size == 0:
        return y

    nyquist = 0.5 * float(sample_rate)
    low_hz, high_hz = cfg.bandpass_hz
    low_norm = max(1e-4, low_hz / nyquist)
    high_norm = min(0.98, high_hz / nyquist)
    if high_norm > low_norm:
        sos = butter(4, [low_norm, high_norm], btype="bandpass", output="sos")
        y = sosfilt(sos, y).astype(np.float32)

    rms = float(np.sqrt(np.mean(np.square(y))))
    if rms > 1e-8:
        gain = cfg.agc_target_rms / rms
        y = (y * np.float32(gain)).astype(np.float32)

    sig_power = float(np.mean(np.square(y))) + 1e-12
    noise_power = sig_power / (10.0 ** (cfg.ambient_noise_snr_db / 10.0))
    noise = rng.normal(0.0, np.sqrt(noise_power), size=y.shape).astype(np.float32)
    y = y + noise

    y = np.clip(y, -cfg.clip_threshold, cfg.clip_threshold).astype(np.float32)
    return np.ascontiguousarray(y, dtype=np.float32)
