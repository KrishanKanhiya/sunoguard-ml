"""DCASE-style Dense Autoencoder baseline for stacked log-mel frame vectors."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from sunoguard.config import DenseAEConfig
from sunoguard.models.base import BaseAnomalyModel


def _make_block(in_dim: int, out_dim: int, dropout: float) -> nn.Sequential:
    layers: list[nn.Module] = [
        nn.Linear(in_dim, out_dim),
        nn.BatchNorm1d(out_dim),
        nn.ReLU(inplace=True),
    ]
    if dropout > 0.0:
        layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


class DenseAutoencoder(BaseAnomalyModel):
    """Symmetric DCASE-style MLP Autoencoder (e.g. 640 -> 128x4 -> 8 -> 128x4 -> 640)."""

    model_type = "dense_ae"

    def __init__(self, cfg: DenseAEConfig) -> None:
        super().__init__()
        self.cfg = cfg

        enc_layers: list[nn.Module] = []
        in_d = cfg.input_dim
        for h_dim in cfg.hidden_dims:
            enc_layers.append(_make_block(in_d, h_dim, cfg.dropout))
            in_d = h_dim
        enc_layers.append(_make_block(in_d, cfg.bottleneck_dim, 0.0))
        self.encoder = nn.Sequential(*enc_layers)

        dec_layers: list[nn.Module] = []
        in_d = cfg.bottleneck_dim
        for h_dim in reversed(cfg.hidden_dims):
            dec_layers.append(_make_block(in_d, h_dim, cfg.dropout))
            in_d = h_dim
        dec_layers.append(nn.Linear(in_d, cfg.input_dim))
        self.decoder = nn.Sequential(*dec_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Reconstruct input stacked-frame vectors of shape (B, input_dim)."""
        z = self.encoder(x)
        return cast(torch.Tensor, self.decoder(z))

    def compute_loss(self, batch_x: torch.Tensor, batch_meta: dict[str, Any]) -> torch.Tensor:
        """Compute MSE reconstruction loss."""
        _ = batch_meta
        recon = self.forward(batch_x)
        return F.mse_loss(recon, batch_x)

    @torch.no_grad()
    def score_units(self, batch_x: torch.Tensor) -> tuple[np.ndarray, np.ndarray | None]:
        """Return per-frame-vector MSE scores of shape (B,) and per-feature error."""
        self.eval()
        recon = self.forward(batch_x)
        sq_err = (recon - batch_x).pow(2)
        unit_scores = sq_err.mean(dim=-1).cpu().numpy().astype(np.float32)
        return unit_scores, sq_err.cpu().numpy().astype(np.float32)

    def export_config(self) -> dict[str, Any]:
        return self.cfg.model_dump(mode="json")

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: dict[str, Any],
        map_location: str | torch.device = "cpu",
    ) -> DenseAutoencoder:
        cfg = DenseAEConfig.model_validate(checkpoint["arch_config"])
        model = cls(cfg)
        model.load_state_dict(checkpoint["state_dict"])
        model.to(map_location)
        model.eval()
        return model
