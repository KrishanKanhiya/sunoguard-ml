"""Tests for manifest builder and audio validation reporting."""

from __future__ import annotations

import json
from pathlib import Path

from sunoguard.config import DataConfig
from sunoguard.data.manifest import build_manifest
from tests.conftest import write_synthetic_wav


def test_build_manifest_counts_and_validation(synthetic_mimii_root: Path, tmp_path: Path) -> None:
    manifest_path = tmp_path / "manifests" / "manifest.parquet"
    cfg = DataConfig(expected_sample_rate=16000, expected_duration_s=2.0, expected_channels=8)

    df, report = build_manifest(synthetic_mimii_root, manifest_path, cfg)
    assert manifest_path.exists()
    assert manifest_path.with_suffix(".csv").exists()
    assert (manifest_path.parent / "manifest_issues.json").exists()

    # 2 SNRs * 2 machine IDs * (5 normal + 2 abnormal) = 28 clips
    assert len(df) == 28
    assert report["valid_files"] == 28
    assert report["invalid_files"] == 0
    assert df["is_valid"].all()


def test_manifest_reports_corrupt_short_and_wrong_sr_without_dropping(
    synthetic_mimii_root: Path,
    tmp_path: Path,
) -> None:
    base_dir = synthetic_mimii_root / "0_dB_valve" / "valve" / "id_00" / "normal"
    # 1) Corrupt WAV
    corrupt_path = base_dir / "99999901.wav"
    corrupt_path.write_bytes(b"NOT_A_VALID_WAV_HEADER")

    # 2) Short WAV
    short_path = base_dir / "99999902.wav"
    write_synthetic_wav(short_path, sr=16000, duration_s=0.4, n_channels=8, seed=77)

    # 3) Wrong sample rate WAV
    wrong_sr_path = base_dir / "99999903.wav"
    write_synthetic_wav(wrong_sr_path, sr=8000, duration_s=2.0, n_channels=8, seed=78)

    manifest_path = tmp_path / "manifests" / "manifest.parquet"
    cfg = DataConfig(expected_sample_rate=16000, expected_duration_s=2.0, expected_channels=8)

    df, report = build_manifest(synthetic_mimii_root, manifest_path, cfg)

    assert len(df) == 31  # None dropped silently
    assert report["valid_files"] == 28
    assert report["invalid_files"] == 3

    issues_json = json.loads((manifest_path.parent / "manifest_issues.json").read_text())
    issue_map = {Path(item["path"]).name: item["issue"] for item in issues_json["issues"]}
    assert "corrupt_unreadable" in issue_map["99999901.wav"]
    assert "wrong_duration" in issue_map["99999902.wav"]
    assert "wrong_sample_rate" in issue_map["99999903.wav"]
