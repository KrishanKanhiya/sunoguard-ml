"""Tests for MIMII downloader verification, safe extraction, and Stage A CLI commands."""

from __future__ import annotations

import zipfile
from pathlib import Path

from typer.testing import CliRunner

from sunoguard.cli import app
from sunoguard.config import DownloadConfig
from sunoguard.data.downloader import download_mimii, md5_file, verify_archive
from tests.conftest import write_synthetic_wav


def test_local_archive_verify_and_extract(tmp_path: Path) -> None:
    src_wav = tmp_path / "src" / "0_dB_valve" / "valve" / "id_00" / "normal" / "00000000.wav"
    write_synthetic_wav(src_wav, sr=16000, duration_s=2.0, n_channels=8)

    data_root = tmp_path / "data_raw"
    data_root.mkdir(parents=True, exist_ok=True)
    archive_path = data_root / "0_dB_valve.zip"

    with zipfile.ZipFile(archive_path, "w") as zf:
        zf.write(src_wav, arcname="0_dB_valve/valve/id_00/normal/00000000.wav")

    expected_md5 = md5_file(archive_path)
    expected_size = archive_path.stat().st_size
    assert verify_archive(archive_path, expected_size=expected_size, expected_md5=expected_md5)
    assert not verify_archive(
        archive_path,
        expected_size=expected_size + 1,
        expected_md5=expected_md5,
    )

    extracted = download_mimii(
        cfg=DownloadConfig(machine_types=["valve"], snr_dbs=[0]),
        data_root=data_root,
        skip_download=True,
    )
    assert extracted == [archive_path]
    assert (data_root / "0_dB_valve" / "valve" / "id_00" / "normal" / "00000000.wav").exists()


def test_cli_stage_a_help_and_commands(synthetic_mimii_root: Path, tmp_path: Path) -> None:
    runner = CliRunner()
    cfg_path = tmp_path / "test_cfg.yaml"
    cfg_path.write_text(
        f"""
project:
  seed: 42
  num_workers: 0
paths:
  data_root: "{synthetic_mimii_root.as_posix()}"
  manifest_path: "{(tmp_path / 'manifests/manifest.parquet').as_posix()}"
  splits_dir: "{(tmp_path / 'splits').as_posix()}"
  cache_dir: "{(tmp_path / 'cache').as_posix()}"
  artifacts_dir: "{(tmp_path / 'artifacts').as_posix()}"
  reports_dir: "{(tmp_path / 'reports').as_posix()}"
data:
  expected_sample_rate: 16000
  expected_duration_s: 2.0
  expected_channels: 8
  split:
    train_ratio: 0.70
    val_ratio: 0.15
    test_ratio: 0.15
""",
        encoding="utf-8",
    )

    res_manifest = runner.invoke(app, ["build-manifest", "--config", str(cfg_path), "--seed", "7"])
    assert res_manifest.exit_code == 0, res_manifest.output

    res_splits = runner.invoke(app, ["make-splits", "--config", str(cfg_path), "--seed", "7"])
    assert res_splits.exit_code == 0, res_splits.output

    res_feat = runner.invoke(app, ["extract-features", "--config", str(cfg_path), "--seed", "7"])
    assert res_feat.exit_code == 0, res_feat.output
