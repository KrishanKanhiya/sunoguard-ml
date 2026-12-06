"""Tests for deterministic feature extraction, train-only scaling, and cache hashing."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from sunoguard.config import DataConfig, FeaturesConfig, SplitConfig
from sunoguard.data.manifest import build_manifest
from sunoguard.data.splits import make_splits
from sunoguard.features.extractor import (
    FeatureExtractor,
    FeatureScaler,
    build_and_cache_features,
    compute_log_mel,
    extract_patches,
    fit_scaler_from_train_records,
    load_mono_audio,
    stack_frames,
)


def test_feature_shapes_and_determinism(synthetic_mimii_root: Path) -> None:
    wav_path = synthetic_mimii_root / "0_dB_valve" / "valve" / "id_00" / "normal" / "00000000.wav"
    cfg_frames = FeaturesConfig(representation="frames", frame_stack=5, n_mels=128)
    cfg_patches = FeaturesConfig(representation="patches", patch_frames=64, patch_hop_frames=32)

    y1 = load_mono_audio(wav_path, target_sr=16000, channel=0)
    y2 = load_mono_audio(wav_path, target_sr=16000, channel=0)
    np.testing.assert_allclose(y1, y2)

    mel1 = compute_log_mel(y1, cfg_frames)
    mel2 = compute_log_mel(y2, cfg_frames)
    assert mel1.shape[0] == 128
    np.testing.assert_allclose(mel1, mel2)

    frames = stack_frames(mel1, frame_stack=cfg_frames.frame_stack)
    assert frames.ndim == 2
    assert frames.shape[1] == 640

    patches = extract_patches(mel1, patch_frames=cfg_patches.patch_frames, patch_hop_frames=32)
    assert patches.ndim == 4
    assert patches.shape[1:] == (1, 128, 64)


def test_scaler_fits_on_train_only_and_cache_invalidates_on_config_change(
    synthetic_mimii_root: Path,
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "manifests" / "manifest.parquet"
    df, _ = build_manifest(
        synthetic_mimii_root,
        manifest_path,
        DataConfig(expected_sample_rate=16000, expected_duration_s=2.0, expected_channels=8),
    )
    splits = make_splits(
        df,
        manifest_path,
        tmp_path / "splits",
        SplitConfig(train_ratio=0.70, val_ratio=0.15, test_ratio=0.15),
        seed=42,
    )

    cfg1 = FeaturesConfig(representation="frames", n_mels=128)
    train_recs = splits["per_machine_id"]["valve/id_00"]["train"]
    scaler = fit_scaler_from_train_records(train_recs, synthetic_mimii_root, cfg1, "valve/id_00")

    # Verify exact match with manual computation over train records only
    vals = []
    for rec in train_recs:
        wav = load_mono_audio(synthetic_mimii_root / rec["path"], target_sr=16000, channel=0)
        vals.append(compute_log_mel(wav, cfg1).astype(np.float64))
    all_train = np.concatenate([v.ravel() for v in vals])
    assert np.isclose(scaler.mean, float(np.mean(all_train)), atol=1e-5)
    assert np.isclose(scaler.std, float(np.std(all_train)), atol=1e-5)

    # Save/load scaler roundtrip
    scaler_file = tmp_path / "scaler.json"
    scaler.save(scaler_file)
    loaded_scaler = FeatureScaler.load(scaler_file)
    assert loaded_scaler == scaler

    # Cache build and config-hash invalidation check
    cache_dir = tmp_path / "cache"
    artifacts_dir = tmp_path / "artifacts"
    idx1 = build_and_cache_features(
        splits, synthetic_mimii_root, cache_dir, artifacts_dir, cfg1, granularity="per_machine_id"
    )
    cfg2 = FeaturesConfig(representation="frames", n_mels=64)
    idx2 = build_and_cache_features(
        splits, synthetic_mimii_root, cache_dir, artifacts_dir, cfg2, granularity="per_machine_id"
    )
    assert idx1["valve/id_00"]["train"].name != idx2["valve/id_00"]["train"].name

    # FeatureExtractor train/inference parity check on same WAV
    ext = FeatureExtractor(cfg1, scaler=loaded_scaler)
    wav_path = synthetic_mimii_root / train_recs[0]["path"]
    out_from_path = ext.extract_from_audio(wav_path)
    out_from_arr = ext.extract_from_audio(
        load_mono_audio(wav_path, target_sr=16000, channel=0),
        source_sr=16000,
    )
    np.testing.assert_allclose(out_from_path.model_inputs, out_from_arr.model_inputs, atol=1e-6)


def test_clip_norm_modes_and_hash_compatibility(synthetic_mimii_root: Path) -> None:
    wav_path = synthetic_mimii_root / "0_dB_valve" / "valve" / "id_00" / "normal" / "00000000.wav"
    wav = load_mono_audio(wav_path, target_sr=16000, channel=0)

    cfg_default = FeaturesConfig(representation="frames", n_mels=128)
    cfg_none = FeaturesConfig(representation="frames", n_mels=128, clip_norm_mode="none")
    cfg_dc = FeaturesConfig(representation="frames", n_mels=128, clip_norm_mode="clip_dc")
    cfg_cmn = FeaturesConfig(representation="frames", n_mels=128, clip_norm_mode="cmn_band")
    assert cfg_default.feature_hash() == cfg_none.feature_hash()
    assert cfg_dc.feature_hash() != cfg_none.feature_hash()
    assert cfg_cmn.feature_hash() != cfg_dc.feature_hash()

    # clip_dc removes constant clip-wide AGC gain offsets (above log_eps floor)
    mel_dc_1 = compute_log_mel(wav, cfg_dc)
    mel_dc_gained = compute_log_mel(wav * 4.0, cfg_dc)
    np.testing.assert_allclose(mel_dc_1, mel_dc_gained, atol=1e-4)

    # cmn_band centers every mel bin across time
    mel_cmn = compute_log_mel(wav, cfg_cmn)
    np.testing.assert_allclose(np.mean(mel_cmn, axis=1), np.zeros(128), atol=1e-5)
