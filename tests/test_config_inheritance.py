"""Tests for base_config YAML inheritance across fan/slider training configs."""

from __future__ import annotations

from pathlib import Path

from sunoguard.config import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_fan_slider_training_configs_load_cleanly() -> None:
    base = load_config(REPO_ROOT / "configs" / "fan_slider_6db.yaml")
    assert base.model.type == "dense_ae"
    assert base.training.granularity == "per_machine_id"
    assert base.features.representation == "frames"
    assert base.evaluation.run_cross_snr is False

    per_type = load_config(
        REPO_ROOT / "configs" / "experiments" / "fan_slider_dense_ae_per_type.yaml"
    )
    assert per_type.model.type == "dense_ae"
    assert per_type.training.granularity == "per_machine_type"
    assert per_type.download.machine_types == ["fan", "slider"]

    conv = load_config(REPO_ROOT / "configs" / "experiments" / "fan_slider_conv_ae.yaml")
    assert conv.model.type == "conv_ae"
    assert conv.features.representation == "patches"
    assert conv.training.batch_size == 64

    cnn = load_config(REPO_ROOT / "configs" / "experiments" / "fan_slider_cnn_embedding.yaml")
    assert cnn.model.type == "cnn_embedding"
    assert cnn.features.representation == "patches"
    assert cnn.training.granularity == "per_machine_type"
    assert cnn.model.cnn_embedding.proxy_target == "machine_id"
