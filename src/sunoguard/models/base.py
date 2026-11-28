"""Common abstract interface for SunoGuard anomaly detection models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn


@dataclass
class ScoringOutput:
    """Per-clip scoring output returned by all anomaly models."""

    unit_scores: np.ndarray
    error_map_2d: np.ndarray | None = None


class BaseAnomalyModel(nn.Module, ABC):
    """Common interface (`fit` / `score` / `save` / `load`) for anomaly detectors."""

    model_type: str = "base"

    @abstractmethod
    def compute_loss(self, batch_x: torch.Tensor, batch_meta: dict[str, Any]) -> torch.Tensor:
        """Compute training/validation scalar loss tensor for one mini-batch."""

    @abstractmethod
    def score_units(self, batch_x: torch.Tensor) -> tuple[np.ndarray, np.ndarray | None]:
        """Return per-unit anomaly scores (shape: [N]) and optional 2D error maps."""

    def fit_post_training(self, train_embeddings_loader: Any, device: torch.device) -> None:
        """Optional post-training step on normal train data (e.g., Mahalanobis/GMM fit)."""
        _ = train_embeddings_loader, device

    def parameter_count(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @abstractmethod
    def export_config(self) -> dict[str, Any]:
        """Return JSON-serializable architecture hyperparameters for checkpointing."""

    def save(self, path: Path, extra: dict[str, Any] | None = None) -> Path:
        """Save model weights and metadata checkpoint to disk."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "model_type": self.model_type,
            "arch_config": self.export_config(),
            "state_dict": self.state_dict(),
        }
        if extra:
            payload.update(extra)
        torch.save(payload, path)
        return path

    @classmethod
    @abstractmethod
    def from_checkpoint(
        cls,
        checkpoint: dict[str, Any],
        map_location: str | torch.device = "cpu",
    ) -> BaseAnomalyModel:
        """Reconstruct a model instance from a loaded checkpoint dictionary."""

    @classmethod
    def load(
        cls,
        path: Path,
        map_location: str | torch.device = "cpu",
    ) -> tuple[BaseAnomalyModel, dict[str, Any]]:
        """Load checkpoint from disk and return (model, checkpoint_dict)."""
        ckpt: dict[str, Any] = torch.load(path, map_location=map_location, weights_only=False)
        model = cls.from_checkpoint(ckpt, map_location=map_location)
        return model, ckpt
