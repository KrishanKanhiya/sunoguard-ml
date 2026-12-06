"""Tests for export, inference contract parity, typed exceptions, and <60s end-to-end smoke."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from sunoguard.config import (
    AppConfig,
    DataConfig,
    EvaluationConfig,
    FeaturesConfig,
    PathsConfig,
    SplitConfig,
    TrainingConfig,
)
from sunoguard.data.manifest import build_manifest
from sunoguard.data.splits import make_splits
from sunoguard.evaluation.evaluator import evaluate_all
from sunoguard.evaluation.report import generate_report
from sunoguard.features.extractor import (
    CorruptAudioError,
    FeatureExtractor,
    FeatureScaler,
    SilentAudioError,
    TooShortAudioError,
    build_and_cache_features,
    load_mono_audio,
)
from sunoguard.inference.exporter import export_all_runs
from sunoguard.inference.predictor import _score_units_with_bundle, predict, resolve_exported_bundle
from sunoguard.training.trainer import Trainer
from tests.conftest import write_synthetic_wav


def test_end_to_end_pipeline_smoke(synthetic_mimii_root: Path, tmp_path: Path) -> None:
    """Tiny end-to-end pipeline smoke test (<60s, no real dataset required)."""
    t0 = time.perf_counter()
    cfg = AppConfig(
        paths=PathsConfig(
            data_root=synthetic_mimii_root,
            manifest_path=tmp_path / "manifests" / "manifest.parquet",
            splits_dir=tmp_path / "splits",
            cache_dir=tmp_path / "cache",
            artifacts_dir=tmp_path / "artifacts",
            reports_dir=tmp_path / "reports",
            mlflow_tracking_uri=f"sqlite:///{(tmp_path / 'mlruns.db').as_posix()}",
        ),
        data=DataConfig(expected_sample_rate=16000, expected_duration_s=2.0, expected_channels=8),
        features=FeaturesConfig(representation="frames", frame_stack=5, n_mels=128),
        training=TrainingConfig(
            granularity="per_machine_id",
            batch_size=16,
            epochs=2,
            lr=1e-3,
            early_stopping_patience=2,
            use_amp=False,
        ),
        evaluation=EvaluationConfig(
            run_cross_snr=False,
            run_ablations=False,
            run_phone_stress_test=True,
        ),
    )
    cfg.data.split = SplitConfig(train_ratio=0.70, val_ratio=0.15, test_ratio=0.15)
    cfg.project.device = "cpu"

    # 1. Manifest + splits + feature extraction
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

    # 2. Train DenseAE on valve/id_00
    trainer = Trainer(cfg)
    trainer.train_all(index, manifest_hash=splits["manifest_hash"], scopes_filter=["valve/id_00"])

    # 3. Evaluate & report
    eval_res = evaluate_all(cfg, scope_filter=["valve/id_00"])
    eval_dir = cfg.paths.reports_dir / cfg.training.granularity / cfg.model.type
    md_path, html_path = generate_report(eval_res, eval_dir)
    assert md_path.exists() and html_path.exists()

    # 4. Export TorchScript + ONNX + model_card.json
    cards = export_all_runs(cfg, scope_filter=["valve/id_00"])
    assert len(cards) == 1
    card = json.loads(cards[0].read_text(encoding="utf-8"))
    bundle_dir = cards[0].parent
    assert (bundle_dir / "model.ts.pt").exists()
    assert (bundle_dir / "model.onnx").exists()
    assert card["machine_type"] == "valve"
    assert card["machine_id"] == "id_00"

    # 5. Train-inference preprocessing parity check
    test_wav = synthetic_mimii_root / splits["per_machine_id"]["valve/id_00"]["test"][0]["path"]
    scaler = FeatureScaler.load(bundle_dir / "scaler.json")
    train_ext = FeatureExtractor(cfg.features, scaler=scaler)
    train_clip = train_ext.extract_from_audio(test_wav)

    inf_ext = FeatureExtractor(
        FeaturesConfig.model_validate(card["feature_config"]),
        scaler=FeatureScaler.load(bundle_dir / str(card["artifacts"]["scaler"])),
    )
    inf_clip = inf_ext.extract_from_audio(test_wav)
    np.testing.assert_allclose(train_clip.model_inputs, inf_clip.model_inputs, atol=1e-6)

    # 6. Inference predict() on TorchScript & ONNX + arbitrary upload formats
    exported_root = cfg.paths.artifacts_dir / "exported"
    pred_out = tmp_path / "preds"
    res_ts = predict(
        test_wav,
        machine_type="valve",
        machine_id="id_00",
        exported_dir=exported_root,
        output_dir=pred_out,
        use_onnx=False,
    )
    res_onnx = predict(
        test_wav,
        machine_type="valve",
        machine_id="id_00",
        exported_dir=exported_root,
        output_dir=pred_out,
        use_onnx=True,
        generate_plots=False,
    )
    assert np.isclose(res_ts["anomaly_score"], res_onnx["anomaly_score"], atol=1e-4)
    assert 0.0 <= res_ts["health_score"] <= 100.0
    assert res_ts["status"] in ("Healthy", "Warning", "Critical")
    assert Path(res_ts["spectrogram_path"]).exists()
    assert Path(res_ts["heatmap_path"]).exists()

    # Arbitrary 44.1 kHz stereo 12s upload (tests resampling, mono selection, and >10s chunking)
    long_wav = tmp_path / "phone_upload_44k_12s.wav"
    write_synthetic_wav(long_wav, sr=44100, duration_s=12.0, n_channels=2, seed=99)
    res_long = predict(
        long_wav,
        machine_type="valve",
        machine_id="id_00",
        exported_dir=exported_root,
        output_dir=pred_out,
        generate_plots=False,
    )
    assert res_long["n_chunks"] >= 2

    # Typed rejection checks
    silent_wav = tmp_path / "silent.wav"
    sf.write(silent_wav, np.zeros(16000, dtype=np.float32), 16000)
    with pytest.raises(SilentAudioError):
        predict(silent_wav, machine_type="valve", machine_id="id_00", exported_dir=exported_root)

    short_wav = tmp_path / "too_short.wav"
    sf.write(short_wav, np.ones(1600, dtype=np.float32) * 0.1, 16000)
    with pytest.raises(TooShortAudioError):
        predict(short_wav, machine_type="valve", machine_id="id_00", exported_dir=exported_root)

    corrupt_wav = tmp_path / "corrupt.wav"
    corrupt_wav.write_bytes(b"BAD_WAV")
    with pytest.raises(CorruptAudioError):
        predict(corrupt_wav, machine_type="valve", machine_id="id_00", exported_dir=exported_root)

    # Also verify raw numpy array input matches file-based prediction
    arr = load_mono_audio(test_wav, target_sr=16000, channel=0)
    res_arr = predict(
        arr,
        machine_type="valve",
        machine_id="id_00",
        source_sr=16000,
        exported_dir=exported_root,
        output_dir=pred_out,
        generate_plots=False,
    )
    assert np.isclose(res_arr["anomaly_score"], res_ts["anomaly_score"], atol=1e-5)
    assert (time.perf_counter() - t0) < 60.0


def test_resolve_exported_bundle_fallback_and_missing_id(tmp_path: Path) -> None:
    """Fallback must select per_machine_type and never silently pick an arbitrary per_machine_id."""
    id00_dir = tmp_path / "models" / "fan" / "id_00"
    id00_dir.mkdir(parents=True)
    (id00_dir / "model_card.json").write_text(
        json.dumps(
            {
                "machine_type": "fan",
                "machine_id": "id_00",
                "scope": "fan/id_00",
                "granularity": "per_machine_id",
                "model_type": "dense_ae",
            }
        ),
        encoding="utf-8",
    )

    assert resolve_exported_bundle(tmp_path, "fan", "id_00") == id00_dir
    with pytest.raises(FileNotFoundError, match="no per_machine_type fallback"):
        resolve_exported_bundle(tmp_path, "fan", "id_99")
    with pytest.raises(FileNotFoundError, match="no per_machine_type fallback"):
        resolve_exported_bundle(tmp_path, "fan", None)

    type_dir = tmp_path / "models" / "fan" / "per_machine_type"
    type_dir.mkdir(parents=True)
    (type_dir / "model_card.json").write_text(
        json.dumps(
            {
                "machine_type": "fan",
                "machine_id": "all",
                "scope": "fan",
                "granularity": "per_machine_type",
                "model_type": "dense_ae",
            }
        ),
        encoding="utf-8",
    )

    assert resolve_exported_bundle(tmp_path, "fan", "id_00") == id00_dir
    assert resolve_exported_bundle(tmp_path, "fan", "id_99") == type_dir
    assert resolve_exported_bundle(tmp_path, "fan", None) == type_dir


def test_cnn_embedding_density_scoring_fails_loudly(tmp_path: Path) -> None:
    """Mahalanobis/GMM bundles must fail loudly instead of silently using neg_max_softmax."""
    import torch

    class _DummyClf(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.zeros((x.shape[0], 4), dtype=torch.float32)

    bundle = tmp_path / "cnn_bundle"
    bundle.mkdir()
    torch.jit.trace(_DummyClf(), torch.randn(1, 1, 16, 16)).save(str(bundle / "model.ts.pt"))
    card = {
        "model_type": "cnn_embedding",
        "model_hyperparams": {"scoring_method": "mahalanobis"},
        "artifacts": {"torchscript": "model.ts.pt", "onnx": "model.onnx"},
    }
    units = np.zeros((2, 1, 16, 16), dtype=np.float32)

    with pytest.raises(ValueError, match="unsupported with use_onnx=True"):
        _score_units_with_bundle(units, bundle, card, use_onnx=True)
    with pytest.raises(FileNotFoundError, match="embeddings.ts.pt"):
        _score_units_with_bundle(units, bundle, card, use_onnx=False)
