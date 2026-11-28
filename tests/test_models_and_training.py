"""Tests for model architectures, save/load roundtrips, and vertical-slice training."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from sunoguard.config import (
    AppConfig,
    CNNEmbeddingConfig,
    ConvAEConfig,
    DataConfig,
    DenseAEConfig,
    FeaturesConfig,
    PathsConfig,
    SplitConfig,
    TrainingConfig,
)
from sunoguard.data.dataset import MIMIIDataset
from sunoguard.data.manifest import build_manifest
from sunoguard.data.splits import make_splits
from sunoguard.features.extractor import FeatureScaler, build_and_cache_features
from sunoguard.models import load_model_checkpoint
from sunoguard.models.cnn_embedding import CNNEmbeddingModel
from sunoguard.models.conv_ae import ConvAutoencoder
from sunoguard.models.dense_ae import DenseAutoencoder
from sunoguard.training.scoring import score_clip_dataset
from sunoguard.training.trainer import Trainer


def test_models_forward_backward_and_roundtrip(tmp_path: Path) -> None:
    # 1. DenseAutoencoder
    dense = DenseAutoencoder(DenseAEConfig(input_dim=640, hidden_dims=[32, 32], bottleneck_dim=4))
    x_dense = torch.randn(8, 640)
    loss_d = dense.compute_loss(x_dense, {})
    loss_d.backward()
    s_d, map_d = dense.score_units(x_dense)
    assert s_d.shape == (8,) and map_d is not None and map_d.shape == (8, 640)

    dense_ckpt = tmp_path / "dense.pt"
    dense.save(dense_ckpt)
    loaded_d, _ = load_model_checkpoint(dense_ckpt)
    s_d2, _ = loaded_d.score_units(x_dense)
    np.testing.assert_allclose(s_d, s_d2, atol=1e-6)

    # 2. ConvAutoencoder
    conv = ConvAutoencoder(ConvAEConfig(channels=[8, 16, 32], bottleneck_dim=16), 128, 64)
    x_patch = torch.randn(4, 1, 128, 64)
    loss_c = conv.compute_loss(x_patch, {})
    loss_c.backward()
    s_c, map_c = conv.score_units(x_patch)
    assert s_c.shape == (4,) and map_c is not None and map_c.shape == (4, 128, 64)

    conv_ckpt = tmp_path / "conv.pt"
    conv.save(conv_ckpt)
    loaded_c, _ = load_model_checkpoint(conv_ckpt)
    s_c2, _ = loaded_c.score_units(x_patch)
    np.testing.assert_allclose(s_c, s_c2, atol=1e-6)

    # 3. CNNEmbeddingModel across scoring modes
    for method in ("neg_max_softmax", "mahalanobis", "gmm"):
        cnn = CNNEmbeddingModel(
            CNNEmbeddingConfig(channels=[8, 16], embedding_dim=16, scoring_method=method),
            label_map={"id_00__0": 0, "id_00__6": 1},
        )
        meta = {"machine_id": ["id_00"] * 6, "snr_db": [0, 6, 0, 6, 0, 6]}
        x_cnn = torch.randn(6, 1, 128, 64)
        loss_cnn = cnn.compute_loss(x_cnn, meta)
        loss_cnn.backward()
        cnn.fit_post_training([(x_cnn, meta)], torch.device("cpu"))
        s_cnn, _ = cnn.score_units(x_cnn)
        assert s_cnn.shape == (6,)

        cnn_ckpt = tmp_path / f"cnn_{method}.pt"
        cnn.save(cnn_ckpt)
        loaded_cnn, _ = load_model_checkpoint(cnn_ckpt)
        s_cnn2, _ = loaded_cnn.score_units(x_cnn)
        np.testing.assert_allclose(s_cnn, s_cnn2, atol=1e-5)


def test_vertical_slice_dense_ae_training_on_one_machine_id(
    synthetic_mimii_root: Path,
    tmp_path: Path,
) -> None:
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
            epochs=3,
            lr=1e-3,
            early_stopping_patience=2,
            use_amp=False,
        ),
    )
    cfg.data.split = SplitConfig(train_ratio=0.70, val_ratio=0.15, test_ratio=0.15)
    cfg.project.device = "cpu"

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

    trainer = Trainer(cfg)
    results = trainer.train_all(
        index,
        manifest_hash=splits["manifest_hash"],
        scopes_filter=["valve/id_00"],
    )
    assert len(results) == 1
    res = results[0]
    assert res.best_ckpt_path.exists()
    assert res.last_ckpt_path.exists()
    assert res.metrics_path.exists()
    assert (res.run_dir / "config_snapshot.yaml").exists()

    # Score held-out test set (normal + abnormal) and verify checkpoint reload parity
    model, ckpt = load_model_checkpoint(res.best_ckpt_path)
    assert "thresholds" in ckpt
    scaler = FeatureScaler.load(index["valve/id_00"]["scaler"])
    test_ds = MIMIIDataset(
        index["valve/id_00"]["test"], cfg, scaler, is_train=False, clip_level=True
    )
    scores, _, metas = score_clip_dataset(model, test_ds, cfg.scoring, torch.device("cpu"))
    labels = np.array([m["label"] for m in metas])
    assert np.mean(scores[labels == 1]) > np.mean(scores[labels == 0])
