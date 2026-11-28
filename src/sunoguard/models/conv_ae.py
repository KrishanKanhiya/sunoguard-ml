"""Symmetric Convolutional Autoencoder on (1, n_mels, patch_frames) log-mel patches."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from sunoguard.config import ConvAEConfig
from sunoguard.models.base import BaseAnomalyModel


class ConvAutoencoder(BaseAnomalyModel):
    """Symmetric 2D Conv Autoencoder with BatchNorm and configurable latent bottleneck."""

    model_type = "conv_ae"

    def __init__(
        self,
        cfg: ConvAEConfig,
        n_mels: int = 128,
        patch_frames: int = 64,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.n_mels = n_mels
        self.patch_frames = patch_frames

        if not cfg.channels:
            raise ValueError("ConvAEConfig.channels must not be empty")

        enc_blocks: list[nn.Module] = []
        in_ch = cfg.in_channels
        for out_ch in cfg.channels:
            enc_blocks.extend(
                [
                    nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=2, padding=1, bias=False),
                    nn.BatchNorm2d(out_ch),
                    nn.ReLU(inplace=True),
                ]
            )
            in_ch = out_ch
        self.encoder = nn.Sequential(*enc_blocks)

        down_factor = 2 ** len(cfg.channels)
        self.latent_h = max(1, n_mels // down_factor)
        self.latent_w = max(1, patch_frames // down_factor)
        flat_dim = in_ch * self.latent_h * self.latent_w

        self.to_bottleneck = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_dim, cfg.bottleneck_dim),
            nn.ReLU(inplace=True),
        )
        self.from_bottleneck = nn.Sequential(
            nn.Linear(cfg.bottleneck_dim, flat_dim),
            nn.ReLU(inplace=True),
        )

        dec_blocks: list[nn.Module] = []
        rev_channels = list(reversed(cfg.channels))
        for idx in range(len(rev_channels) - 1):
            c_in = rev_channels[idx]
            c_out = rev_channels[idx + 1]
            dec_blocks.extend(
                [
                    nn.ConvTranspose2d(
                        c_in,
                        c_out,
                        kernel_size=3,
                        stride=2,
                        padding=1,
                        output_padding=1,
                        bias=False,
                    ),
                    nn.BatchNorm2d(c_out),
                    nn.ReLU(inplace=True),
                ]
            )
        dec_blocks.append(
            nn.ConvTranspose2d(
                rev_channels[-1],
                cfg.in_channels,
                kernel_size=3,
                stride=2,
                padding=1,
                output_padding=1,
            )
        )
        self.decoder = nn.Sequential(*dec_blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Reconstruct log-mel patch tensor of shape (B, 1, n_mels, patch_frames)."""
        h = self.encoder(x)
        z = self.to_bottleneck(h)
        h_dec = self.from_bottleneck(z).view(
            x.shape[0], self.cfg.channels[-1], self.latent_h, self.latent_w
        )
        out = self.decoder(h_dec)
        if out.shape[-2:] != x.shape[-2:]:
            out = F.interpolate(out, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return cast(torch.Tensor, out)

    def compute_loss(self, batch_x: torch.Tensor, batch_meta: dict[str, Any]) -> torch.Tensor:
        """Compute MSE reconstruction loss across patches."""
        _ = batch_meta
        recon = self.forward(batch_x)
        return F.mse_loss(recon, batch_x)

    @torch.no_grad()
    def score_units(self, batch_x: torch.Tensor) -> tuple[np.ndarray, np.ndarray | None]:
        """Return per-patch MSE scores (B,) and 2D error maps (B, n_mels, patch_frames)."""
        self.eval()
        recon = self.forward(batch_x)
        sq_err = (recon - batch_x).pow(2)
        unit_scores = sq_err.mean(dim=(1, 2, 3)).cpu().numpy().astype(np.float32)
        error_maps = sq_err.squeeze(1).cpu().numpy().astype(np.float32)
        return unit_scores, error_maps

    def export_config(self) -> dict[str, Any]:
        return {
            **self.cfg.model_dump(mode="json"),
            "n_mels": self.n_mels,
            "patch_frames": self.patch_frames,
        }

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: dict[str, Any],
        map_location: str | torch.device = "cpu",
    ) -> ConvAutoencoder:
        raw = dict(checkpoint["arch_config"])
        n_mels = int(raw.pop("n_mels", 128))
        patch_frames = int(raw.pop("patch_frames", 64))
        cfg = ConvAEConfig.model_validate(raw)
        model = cls(cfg, n_mels=n_mels, patch_frames=patch_frames)
        model.load_state_dict(checkpoint["state_dict"])
        model.to(map_location)
        model.eval()
        return model
