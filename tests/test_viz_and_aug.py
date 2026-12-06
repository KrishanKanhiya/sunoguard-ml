"""Tests for train-only audio/SpecAugment augmentations and PNG visualization utilities."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from sunoguard.config import AugmentationConfig, FeaturesConfig
from sunoguard.data.augmentations import TrainAudioAugmentor
from sunoguard.features.extractor import compute_log_mel, load_mono_audio
from sunoguard.viz.plots import save_error_heatmap_png, save_log_mel_png, save_waveform_png


def test_augmentations_deterministic_and_non_empty(synthetic_mimii_root: Path) -> None:
    wav_path = synthetic_mimii_root / "0_dB_valve" / "valve" / "id_00" / "normal" / "00000000.wav"
    wav = load_mono_audio(wav_path, target_sr=16000, channel=0)
    mel = compute_log_mel(wav, FeaturesConfig(representation="frames"))

    aug = TrainAudioAugmentor(
        AugmentationConfig(
            enabled=True,
            gaussian_noise_prob=1.0,
            random_gain_prob=1.0,
            time_shift_prob=1.0,
            mic_lowpass_prob=1.0,
            mic_highpass_prob=1.0,
            spec_augment_prob=1.0,
        ),
        sample_rate=16000,
    )
    wav_a = aug.augment_waveform(wav, np.random.default_rng(42))
    wav_b = aug.augment_waveform(wav, np.random.default_rng(42))
    np.testing.assert_allclose(wav_a, wav_b)
    assert wav_a.shape == wav.shape
    assert not np.allclose(wav_a, wav)

    mel_a = aug.augment_spectrogram(mel, np.random.default_rng(42))
    mel_b = aug.augment_spectrogram(mel, np.random.default_rng(42))
    np.testing.assert_allclose(mel_a, mel_b)
    assert mel_a.shape == mel.shape

    aug_off = TrainAudioAugmentor(AugmentationConfig(enabled=False), sample_rate=16000)
    np.testing.assert_allclose(aug_off.augment_waveform(wav, np.random.default_rng(1)), wav)


def test_viz_png_exports(synthetic_mimii_root: Path, tmp_path: Path) -> None:
    wav_path = synthetic_mimii_root / "0_dB_valve" / "valve" / "id_00" / "normal" / "00000000.wav"
    wav = load_mono_audio(wav_path, target_sr=16000, channel=0)
    mel = compute_log_mel(wav, FeaturesConfig())
    frame_err = np.abs(mel.mean(axis=0))

    wf_png = save_waveform_png(wav, 16000, tmp_path / "viz" / "waveform.png")
    mel_png = save_log_mel_png(mel, 16000, 512, tmp_path / "viz" / "mel.png")
    hm_png = save_error_heatmap_png(
        mel,
        frame_err,
        16000,
        512,
        tmp_path / "viz" / "heatmap.png",
        error_map_2d=np.abs(mel),
        threshold=1.5,
    )
    for png in (wf_png, mel_png, hm_png):
        assert png.exists() and png.stat().st_size > 1000
