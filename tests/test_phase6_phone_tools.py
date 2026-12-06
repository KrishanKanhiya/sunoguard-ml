"""Tests for Phase 6 real-phone ingestion and evaluation CLI tooling (synthetic fixtures only)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from sunoguard.data.phone_ingest import ingest_phone_recordings
from sunoguard.evaluation.real_phone import evaluate_real_phone

REPO_ROOT = Path(__file__).resolve().parents[1]
V1_RELEASE_DIR = REPO_ROOT / "artifacts" / "release" / "v1.0.0"


def _write_synthetic_phone_fixture(path: Path, *, anomalous: bool, seed: int) -> None:
    """Create a clearly labeled synthetic WAV fixture matching phone intake dimensions."""
    sr = 16000
    n = 10 * sr
    t = np.arange(n, dtype=np.float32) / float(sr)
    rng = np.random.default_rng(seed)
    if not anomalous:
        wave = (0.04 * rng.standard_normal(n) + 0.015 * np.sin(2.0 * np.pi * 180.0 * t)).astype(
            np.float32
        )
    else:
        impulses = ((np.arange(n) % 2000) < 40).astype(np.float32)
        chirp = np.sin(2.0 * np.pi * (900.0 + 1400.0 * t) * t).astype(np.float32)
        wave = np.clip(0.75 * impulses + 0.45 * chirp, -0.95, 0.95).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), wave, sr, format="WAV", subtype="PCM_16")


def test_ingest_blocks_calibration_leakage(tmp_path: Path) -> None:
    """Verify calibration rejects abnormal labels and overlapping session_ids."""
    wav = tmp_path / "wavs" / "clip.wav"
    _write_synthetic_phone_fixture(wav, anomalous=False, seed=1)

    csv_abn = tmp_path / "abn_cal.csv"
    with csv_abn.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "clip_path",
                "machine_type",
                "machine_model_id",
                "unit_name",
                "session_id",
                "split_role",
                "label",
            ]
        )
        w.writerow([str(wav), "fan", "id_02", "synthetic_unit", "s1", "calibration", "abnormal"])

    with pytest.raises(ValueError, match="calibration row must have label='normal'"):
        ingest_phone_recordings(csv_abn, tmp_path / "m1.json", min_calibration_duration_s=10.0)

    csv_overlap = tmp_path / "overlap.csv"
    with csv_overlap.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "clip_path",
                "machine_type",
                "machine_model_id",
                "unit_name",
                "session_id",
                "split_role",
                "label",
            ]
        )
        w.writerow(
            [str(wav), "fan", "id_02", "synthetic_unit", "shared_s", "calibration", "normal"]
        )
        w.writerow([str(wav), "fan", "id_02", "synthetic_unit", "shared_s", "eval", "normal"])

    with pytest.raises(ValueError, match="Leakage blocked"):
        ingest_phone_recordings(csv_overlap, tmp_path / "m2.json", min_calibration_duration_s=10.0)


def test_ingest_and_evaluate_real_phone_synthetic_fixture(tmp_path: Path) -> None:
    """End-to-end test of ingest_phone_recordings -> evaluate_real_phone on synthetic fixtures."""
    rows: list[list[str]] = []
    # 4 calibration normal clips (40s total, test override min=30s)
    for i in range(4):
        p = tmp_path / "wavs" / f"cal_{i}.wav"
        _write_synthetic_phone_fixture(p, anomalous=False, seed=10 + i)
        rows.append(
            [
                str(p),
                "fan",
                "id_02",
                "synthetic_fan_fixture",
                "sess_cal",
                "calibration",
                "normal",
            ]
        )

    # 3 eval normal + 3 eval abnormal clips in disjoint sess_eval
    for i in range(3):
        p_n = tmp_path / "wavs" / f"eval_n_{i}.wav"
        _write_synthetic_phone_fixture(p_n, anomalous=False, seed=20 + i)
        rows.append(
            [
                str(p_n),
                "fan",
                "id_02",
                "synthetic_fan_fixture",
                "sess_eval",
                "eval",
                "normal",
            ]
        )
        p_a = tmp_path / "wavs" / f"eval_a_{i}.wav"
        _write_synthetic_phone_fixture(p_a, anomalous=True, seed=30 + i)
        rows.append(
            [
                str(p_a),
                "fan",
                "id_02",
                "synthetic_fan_fixture",
                "sess_eval",
                "eval",
                "abnormal",
            ]
        )

    csv_path = tmp_path / "meta.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "clip_path",
                "machine_type",
                "machine_model_id",
                "unit_name",
                "session_id",
                "split_role",
                "label",
            ]
        )
        w.writerows(rows)

    manifest_path = tmp_path / "phone_manifest.json"
    manifest = ingest_phone_recordings(
        csv_path, manifest_path, min_calibration_duration_s=30.0
    )
    assert manifest["total_valid_clips"] == 10
    assert manifest["total_rejected_clips"] == 0
    unit_info = manifest["units"]["fan/id_02::synthetic_fan_fixture"]
    assert unit_info["meets_min_calibration_duration"] is True

    out_json = tmp_path / "real_eval.json"
    report = evaluate_real_phone(
        manifest_path=manifest_path,
        release_dir=V1_RELEASE_DIR,
        output_json_path=out_json,
        use_onnx=True,
    )
    assert out_json.exists()
    assert out_json.with_suffix(".md").exists()
    unit_res = report["units"]["fan/id_02::synthetic_fan_fixture"]
    assert unit_res["calibrated_real_phone"]["roc_auc"] is not None
    assert unit_res["calibrated_real_phone"]["roc_auc"] >= 0.9
    parsed = json.loads(out_json.read_text(encoding="utf-8"))
    assert "simulator_gap" in parsed["units"]["fan/id_02::synthetic_fan_fixture"]
