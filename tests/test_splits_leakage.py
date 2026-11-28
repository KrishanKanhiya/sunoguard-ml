"""Tests guaranteeing zero leakage across train/val/test splits."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from sunoguard.config import DataConfig, SplitConfig
from sunoguard.data.manifest import build_manifest
from sunoguard.data.splits import SplitLeakageError, assert_no_leakage, load_splits, make_splits


def test_leak_free_splits_and_reproducibility(synthetic_mimii_root: Path, tmp_path: Path) -> None:
    manifest_path = tmp_path / "manifests" / "manifest.parquet"
    data_cfg = DataConfig(expected_sample_rate=16000, expected_duration_s=2.0, expected_channels=8)
    df, _ = build_manifest(synthetic_mimii_root, manifest_path, data_cfg)

    split_cfg = SplitConfig(train_ratio=0.70, val_ratio=0.15, test_ratio=0.15)
    splits_dir_1 = tmp_path / "splits1"
    splits_dir_2 = tmp_path / "splits2"

    p1 = make_splits(df, manifest_path, splits_dir_1, split_cfg, seed=42)
    p2 = make_splits(df, manifest_path, splits_dir_2, split_cfg, seed=42)

    assert p1["per_machine_id"] == p2["per_machine_id"]
    loaded = load_splits(splits_dir_1)

    for scope, rec in loaded["per_machine_id"].items():
        assert len(rec["train"]) >= 1
        assert len(rec["val"]) >= 1
        assert len(rec["test"]) >= 1
        assert all(r["label"] == 0 for r in rec["train"]), f"Abnormal in train: {scope}"
        assert all(r["label"] == 0 for r in rec["val"]), f"Abnormal in val: {scope}"

        train_paths = {r["path"] for r in rec["train"]}
        val_paths = {r["path"] for r in rec["val"]}
        test_paths = {r["path"] for r in rec["test"]}
        assert train_paths.isdisjoint(val_paths)
        assert train_paths.isdisjoint(test_paths)
        assert val_paths.isdisjoint(test_paths)

        train_hashes = {r["file_hash"] for r in rec["train"]}
        val_hashes = {r["file_hash"] for r in rec["val"]}
        test_hashes = {r["file_hash"] for r in rec["test"]}
        assert train_hashes.isdisjoint(val_hashes)
        assert train_hashes.isdisjoint(test_hashes)
        assert val_hashes.isdisjoint(test_hashes)


def test_duplicate_file_hash_never_leaks_across_splits(
    synthetic_mimii_root: Path, tmp_path: Path
) -> None:
    # Duplicate an existing normal WAV under a different filename
    src = synthetic_mimii_root / "0_dB_valve" / "valve" / "id_00" / "normal" / "00000000.wav"
    dup = synthetic_mimii_root / "0_dB_valve" / "valve" / "id_00" / "normal" / "00000099.wav"
    shutil.copy2(src, dup)

    manifest_path = tmp_path / "manifests" / "manifest.parquet"
    data_cfg = DataConfig(expected_sample_rate=16000, expected_duration_s=2.0, expected_channels=8)
    df, _ = build_manifest(synthetic_mimii_root, manifest_path, data_cfg)

    split_cfg = SplitConfig(train_ratio=0.70, val_ratio=0.15, test_ratio=0.15)
    payload = make_splits(df, manifest_path, tmp_path / "splits", split_cfg, seed=123)
    assert_no_leakage(payload["per_machine_id"]["valve/id_00"], scope_name="valve/id_00")


def test_assert_no_leakage_detects_abnormal_and_hash_overlap() -> None:
    bad_records = {
        "train": [{"path": "a.wav", "file_hash": "h1", "label": 1}],
        "val": [{"path": "b.wav", "file_hash": "h2", "label": 0}],
        "test": [{"path": "c.wav", "file_hash": "h3", "label": 1}],
    }
    with pytest.raises(SplitLeakageError):
        assert_no_leakage(bad_records)

    overlap_hash = {
        "train": [{"path": "a.wav", "file_hash": "same", "label": 0}],
        "val": [{"path": "b.wav", "file_hash": "same", "label": 0}],
        "test": [{"path": "c.wav", "file_hash": "h3", "label": 1}],
    }
    with pytest.raises(SplitLeakageError):
        assert_no_leakage(overlap_hash)
