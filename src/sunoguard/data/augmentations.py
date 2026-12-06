"""Train-only waveform and spectrogram augmentations simulating smartphone variance."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfilt

from sunoguard.config import AugmentationConfig


class TrainAudioAugmentor:
    """Deterministic-friendly train-time waveform and SpecAugment transformations."""

    def __init__(self, cfg: AugmentationConfig, sample_rate: int = 16000) -> None:
        self.cfg = cfg
        self.sample_rate = sample_rate

    def needs_waveform_aug(self) -> bool:
        """Return True if any waveform-domain augmentation has non-zero probability."""
        if not self.cfg.enabled:
            return False
        return (
            self.cfg.gaussian_noise_prob > 0
            or self.cfg.random_gain_prob > 0
            or self.cfg.time_shift_prob > 0
            or self.cfg.mic_lowpass_prob > 0
            or self.cfg.mic_highpass_prob > 0
        )

    def augment_waveform(self, waveform: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Apply random gain, time-shift, Gaussian noise, and mic low-pass filter."""
        if not self.cfg.enabled:
            return waveform

        y = waveform.astype(np.float32, copy=True)

        if rng.random() < self.cfg.random_gain_prob:
            gain_db = float(rng.uniform(*self.cfg.random_gain_db))
            y = y * np.float32(10.0 ** (gain_db / 20.0))

        if rng.random() < self.cfg.time_shift_prob and y.shape[0] > 1:
            max_shift = max(1, int(y.shape[0] * self.cfg.time_shift_max_frac))
            shift = int(rng.integers(-max_shift, max_shift + 1))
            y = np.roll(y, shift)

        if rng.random() < self.cfg.mic_lowpass_prob:
            nyquist = 0.5 * float(self.sample_rate)
            low_hz, high_hz = self.cfg.mic_lowpass_cutoff_hz
            cutoff = float(rng.uniform(low_hz, min(high_hz, nyquist * 0.95)))
            sos = butter(4, cutoff / nyquist, btype="lowpass", output="sos")
            y = sosfilt(sos, y).astype(np.float32)

        if rng.random() < self.cfg.mic_highpass_prob:
            nyquist = 0.5 * float(self.sample_rate)
            low_hz, high_hz = self.cfg.mic_highpass_cutoff_hz
            cutoff = float(rng.uniform(max(20.0, low_hz), min(high_hz, nyquist * 0.5)))
            sos = butter(4, cutoff / nyquist, btype="highpass", output="sos")
            y = sosfilt(sos, y).astype(np.float32)

        if rng.random() < self.cfg.gaussian_noise_prob:
            snr_db = float(rng.uniform(*self.cfg.gaussian_noise_snr_db))
            sig_power = float(np.mean(np.square(y))) + 1e-12
            noise_power = sig_power / (10.0 ** (snr_db / 10.0))
            noise = rng.normal(0.0, np.sqrt(noise_power), size=y.shape).astype(np.float32)
            y = y + noise

        return np.ascontiguousarray(y, dtype=np.float32)

    def augment_spectrogram(self, log_mel: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Apply SpecAugment frequency and time masking in-place on a copy."""
        if not self.cfg.enabled or rng.random() >= self.cfg.spec_augment_prob:
            return log_mel

        out = log_mel.astype(np.float32, copy=True)
        n_mels, n_frames = out.shape
        fill_val = float(np.mean(out))

        if self.cfg.freq_mask_max_width > 0 and n_mels > 1:
            f_width = int(rng.integers(0, min(self.cfg.freq_mask_max_width, n_mels) + 1))
            if f_width > 0:
                f0 = int(rng.integers(0, n_mels - f_width + 1))
                out[f0 : f0 + f_width, :] = fill_val

        if self.cfg.time_mask_max_width > 0 and n_frames > 1:
            t_width = int(rng.integers(0, min(self.cfg.time_mask_max_width, n_frames) + 1))
            if t_width > 0:
                t0 = int(rng.integers(0, n_frames - t_width + 1))
                out[:, t0 : t0 + t_width] = fill_val

        return out

    def augment_normalized_log_mel(
        self,
        log_mel_norm: np.ndarray,
        rng: np.random.Generator,
        scaler_mean: float,
        scaler_std: float,
        fmax: float = 8000.0,
    ) -> np.ndarray:
        """Fast spectrogram-domain equivalents of gain, shift, mic-LPF, noise, and SpecAugment."""
        if not self.cfg.enabled:
            return log_mel_norm

        out = log_mel_norm.astype(np.float32, copy=True)
        n_mels, n_frames = out.shape
        denom = max(scaler_std, 1e-6)

        if rng.random() < self.cfg.random_gain_prob:
            gain_db = float(rng.uniform(*self.cfg.random_gain_db))
            # log10(power * 10^(g/10)) = log10(power) + g/10
            out += np.float32((gain_db / 10.0) / denom)

        if rng.random() < self.cfg.time_shift_prob and n_frames > 1:
            max_shift = max(1, int(n_frames * self.cfg.time_shift_max_frac))
            shift = int(rng.integers(-max_shift, max_shift + 1))
            out = np.roll(out, shift, axis=1)

        if rng.random() < self.cfg.mic_lowpass_prob:
            low_hz, high_hz = self.cfg.mic_lowpass_cutoff_hz
            cutoff = float(rng.uniform(low_hz, high_hz))
            cutoff_bin = int(np.clip((cutoff / max(fmax, 1.0)) * n_mels, 1, n_mels - 1))
            taper = np.linspace(0.0, -1.2 / denom, n_mels - cutoff_bin, dtype=np.float32)
            out[cutoff_bin:, :] += taper[:, None]

        if rng.random() < self.cfg.mic_highpass_prob:
            low_hz, high_hz = self.cfg.mic_highpass_cutoff_hz
            cutoff = float(rng.uniform(low_hz, high_hz))
            cutoff_bin = int(np.clip((cutoff / max(fmax, 1.0)) * n_mels, 1, n_mels - 1))
            taper = np.linspace(-1.2 / denom, 0.0, cutoff_bin, dtype=np.float32)
            out[:cutoff_bin, :] += taper[:, None]

        if rng.random() < self.cfg.gaussian_noise_prob:
            snr_db = float(rng.uniform(*self.cfg.gaussian_noise_snr_db))
            noise_scale = np.float32((0.15 * 10.0 ** (-snr_db / 20.0)) / denom)
            out += rng.normal(0.0, noise_scale, size=out.shape).astype(np.float32)

        return self.augment_spectrogram(out, rng)
