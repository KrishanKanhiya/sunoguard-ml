"""Model registry, factory, and checkpoint loaders (lazy PyTorch imports)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

    from sunoguard.config import AppConfig
    from sunoguard.models.base import BaseAnomalyModel


def build_model(
    cfg: AppConfig,
    label_map: dict[str, int] | None = None,
) -> BaseAnomalyModel:
    """Instantiate an anomaly detection model from AppConfig."""
    from sunoguard.models.cnn_embedding import CNNEmbeddingModel
    from sunoguard.models.conv_ae import ConvAutoencoder
    from sunoguard.models.dense_ae import DenseAutoencoder

    m_type = cfg.model.type
    if m_type == "dense_ae":
        expected_in = cfg.features.n_mels * cfg.features.frame_stack
        if cfg.model.dense_ae.input_dim != expected_in:
            raise ValueError(
                f"DenseAE input_dim ({cfg.model.dense_ae.input_dim}) != "
                f"n_mels * frame_stack ({expected_in})"
            )
        return DenseAutoencoder(cfg.model.dense_ae)
    if m_type == "conv_ae":
        return ConvAutoencoder(
            cfg.model.conv_ae,
            n_mels=cfg.features.n_mels,
            patch_frames=cfg.features.patch_frames,
        )
    if m_type == "cnn_embedding":
        if not label_map:
            raise ValueError("CNNEmbeddingModel requires a non-empty proxy label_map")
        return CNNEmbeddingModel(cfg.model.cnn_embedding, label_map=label_map, in_channels=1)
    raise ValueError(f"Unsupported single model type '{m_type}' for build_model()")


def load_model_checkpoint(
    path: Path,
    map_location: str | torch.device = "cpu",
) -> tuple[BaseAnomalyModel, dict[str, Any]]:
    """Load any supported SunoGuard model checkpoint by inspecting its model_type."""
    import torch

    from sunoguard.models.cnn_embedding import CNNEmbeddingModel
    from sunoguard.models.conv_ae import ConvAutoencoder
    from sunoguard.models.dense_ae import DenseAutoencoder

    registry: dict[str, type[BaseAnomalyModel]] = {
        "dense_ae": DenseAutoencoder,
        "conv_ae": ConvAutoencoder,
        "cnn_embedding": CNNEmbeddingModel,
    }
    ckpt: dict[str, Any] = torch.load(path, map_location=map_location, weights_only=False)
    m_type = str(ckpt.get("model_type", ""))
    cls = registry.get(m_type)
    if cls is None:
        raise ValueError(f"Unknown model_type '{m_type}' in checkpoint {path}")
    return cls.from_checkpoint(ckpt, map_location=map_location), ckpt
