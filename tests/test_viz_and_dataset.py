"""Tests for PyTorch Dataset and deterministic DataLoader."""

from __future__ import annotations

from pathlib import Path

import torch

from sunoguard.config import AppConfig, DataConfig, FeaturesConfig, PathsConfig, SplitConfig
from sunoguard.data.dataset import MIMIIDataset, make_dataloader
from sunoguard.data.manifest import build_manifest
from sunoguard.data.splits import make_splits
from sunoguard.features.extractor import FeatureScaler, build_and_cache_features


def test_dataset_and_deterministic_dataloader(
    synthetic_mimii_root: Path, tmp_path: Path
) -> None:
    cfg = AppConfig(
        paths=PathsConfig(
            data_root=synthetic_mimii_root,
            manifest_path=tmp_path / "manifests" / "manifest.parquet",
            splits_dir=tmp_path / "splits",
            cache_dir=tmp_path / "cache",
            artifacts_dir=tmp_path / "artifacts",
            reports_dir=tmp_path / "reports",
        ),
        data=DataConfig(expected_sample_rate=16000, expected_duration_s=2.0, expected_channels=8),
        features=FeaturesConfig(representation="frames", frame_stack=5, n_mels=128),
    )
    cfg.data.split = SplitConfig(train_ratio=0.70, val_ratio=0.15, test_ratio=0.15)

    df, _ = build_manifest(synthetic_mimii_root, cfg.paths.manifest_path, cfg.data)
    splits = make_splits(df, cfg.paths.manifest_path, cfg.paths.splits_dir, cfg.data.split, seed=42)
    index = build_and_cache_features(
        splits,
        synthetic_mimii_root,
        cfg.paths.cache_dir,
        cfg.paths.artifacts_dir,
        cfg.features,
        granularity="per_machine_id",
    )

    scope_info = index["valve/id_00"]
    scaler = FeatureScaler.load(scope_info["scaler"])

    train_ds = MIMIIDataset(scope_info["train"], cfg, scaler, is_train=True, seed=42)
    val_ds = MIMIIDataset(scope_info["val"], cfg, scaler, is_train=False, seed=42)
    test_clip_ds = MIMIIDataset(
        scope_info["test"], cfg, scaler, is_train=False, clip_level=True, seed=42
    )

    assert len(train_ds) > 0
    assert len(val_ds) > 0
    assert len(test_clip_ds) > 0

    train_loader = make_dataloader(train_ds, batch_size=8, shuffle=True, num_workers=0, seed=42)
    batch_x, batch_meta = next(iter(train_loader))
    assert batch_x.shape[1] == 640
    assert torch.all(batch_meta["label"] == 0)

    # Validation dataset must be strictly deterministic across reads (no augmentation)
    v0_a, _ = val_ds[0]
    v0_b, _ = val_ds[0]
    torch.testing.assert_close(v0_a, v0_b)
