"""Self-supervised CNN Embedding model trained on normal-only proxy labels."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.covariance import LedoitWolf
from sklearn.mixture import GaussianMixture

from sunoguard.config import CNNEmbeddingConfig
from sunoguard.models.base import BaseAnomalyModel
from sunoguard.utils.logging import get_logger

logger = get_logger(__name__)


def build_proxy_label_map(
    machine_ids: list[str],
    snrs: list[int],
    proxy_target: str,
) -> dict[str, int]:
    """Build deterministic proxy class mapping from normal training metadata."""
    keys: set[str] = set()
    unique_ids = set(machine_ids)
    unique_snrs = set(snrs)

    effective_target = proxy_target
    if proxy_target == "machine_id" and len(unique_ids) <= 1 and len(unique_snrs) > 1:
        logger.warning(
            "Only 1 machine_id in training scope; falling back proxy_target to 'snr'."
        )
        effective_target = "snr"

    for mid, snr in zip(machine_ids, snrs, strict=True):
        if effective_target == "machine_id":
            keys.add(str(mid))
        elif effective_target == "snr":
            keys.add(str(snr))
        else:
            keys.add(f"{mid}__{snr}")

    return {k: idx for idx, k in enumerate(sorted(keys))}


def encode_proxy_key(
    machine_id: str,
    snr_db: int,
    proxy_target: str,
    label_map: dict[str, int],
) -> int:
    """Resolve proxy target string to class integer index."""
    if proxy_target == "machine_id" and str(machine_id) in label_map:
        return label_map[str(machine_id)]
    if proxy_target == "snr" and str(snr_db) in label_map:
        return label_map[str(snr_db)]
    combo = f"{machine_id}__{snr_db}"
    if combo in label_map:
        return label_map[combo]
    if str(snr_db) in label_map:
        return label_map[str(snr_db)]
    if str(machine_id) in label_map:
        return label_map[str(machine_id)]
    return 0


class CNNEmbeddingModel(BaseAnomalyModel):
    """CNN feature extractor trained via self-supervised proxy classification on normal clips."""

    model_type = "cnn_embedding"

    def __init__(
        self,
        cfg: CNNEmbeddingConfig,
        label_map: dict[str, int],
        in_channels: int = 1,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.label_map = label_map
        self.n_classes = max(1, len(label_map))
        self.in_channels = in_channels

        blocks: list[nn.Module] = []
        c_in = in_channels
        for c_out in cfg.channels:
            blocks.extend(
                [
                    nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(c_out),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(kernel_size=2),
                ]
            )
            c_in = c_out

        self.backbone = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.embed_proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c_in, cfg.embedding_dim),
            nn.BatchNorm1d(cfg.embedding_dim),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Linear(cfg.embedding_dim, self.n_classes)

        # Fitted post-training on normal training embeddings for Mahalanobis / GMM scoring.
        self._class_means: np.ndarray | None = None
        self._precision: np.ndarray | None = None
        self._gmm: GaussianMixture | None = None

    def extract_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """Compute embedding vector of shape (B, embedding_dim)."""
        feat = self.pool(self.backbone(x))
        return cast(torch.Tensor, self.embed_proj(feat))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return proxy classification logits of shape (B, n_classes)."""
        emb = self.extract_embedding(x)
        return cast(torch.Tensor, self.classifier(emb))

    def _batch_targets(self, batch_meta: dict[str, Any], device: torch.device) -> torch.Tensor:
        m_ids = batch_meta["machine_id"]
        snrs = batch_meta["snr_db"]
        targets = [
            encode_proxy_key(str(m), int(s), self.cfg.proxy_target, self.label_map)
            for m, s in zip(m_ids, snrs, strict=True)
        ]
        return torch.tensor(targets, dtype=torch.long, device=device)

    def compute_loss(self, batch_x: torch.Tensor, batch_meta: dict[str, Any]) -> torch.Tensor:
        """Compute Cross-Entropy loss on proxy task (normal clips only)."""
        logits = self.forward(batch_x)
        targets = self._batch_targets(batch_meta, batch_x.device)
        return F.cross_entropy(logits, targets)

    @torch.no_grad()
    def fit_post_training(self, train_loader: Any, device: torch.device) -> None:
        """Fit class centroids, Ledoit-Wolf precision matrix, and optional GMM on normal data."""
        self.eval()
        all_embs: list[np.ndarray] = []
        all_targets: list[np.ndarray] = []

        for batch_x, batch_meta in train_loader:
            batch_x = batch_x.to(device)
            emb = self.extract_embedding(batch_x).cpu().numpy()
            targets = self._batch_targets(batch_meta, torch.device("cpu")).numpy()
            all_embs.append(emb)
            all_targets.append(targets)

        embs = np.concatenate(all_embs, axis=0).astype(np.float64)
        targets_arr = np.concatenate(all_targets, axis=0)

        means: list[np.ndarray] = []
        centered_parts: list[np.ndarray] = []
        for c in sorted(set(targets_arr.tolist())):
            class_embs = embs[targets_arr == c]
            mean_c = np.mean(class_embs, axis=0)
            means.append(mean_c)
            centered_parts.append(class_embs - mean_c)

        self._class_means = np.stack(means, axis=0)
        centered = np.concatenate(centered_parts, axis=0)
        if centered.shape[0] >= 2:
            cov = LedoitWolf(assume_centered=True).fit(centered)
            self._precision = cov.precision_
        else:
            self._precision = np.eye(embs.shape[1], dtype=np.float64)

        if self.cfg.scoring_method == "gmm":
            n_comp = min(self.cfg.gmm_components, max(1, embs.shape[0] // 2))
            self._gmm = GaussianMixture(
                n_components=n_comp,
                covariance_type="diag",
                reg_covar=1e-4,
                random_state=42,
            ).fit(embs)

    @torch.no_grad()
    def score_units(self, batch_x: torch.Tensor) -> tuple[np.ndarray, np.ndarray | None]:
        """Score patches using neg_max_softmax, Mahalanobis distance, or GMM NLL."""
        self.eval()
        emb = self.extract_embedding(batch_x)

        if self.cfg.scoring_method == "neg_max_softmax" or self._class_means is None:
            logits = self.classifier(emb)
            probs = F.softmax(logits, dim=-1)
            max_prob, _ = probs.max(dim=-1)
            scores = (-max_prob).cpu().numpy().astype(np.float32)
            return scores, None

        emb_np = emb.cpu().numpy().astype(np.float64)
        if self.cfg.scoring_method == "gmm" and self._gmm is not None:
            scores = (-self._gmm.score_samples(emb_np)).astype(np.float32)
            return scores, None

        assert self._precision is not None
        dists: list[np.ndarray] = []
        for mean_c in self._class_means:
            diff = emb_np - mean_c[None, :]
            m_dist = np.sum((diff @ self._precision) * diff, axis=1)
            dists.append(m_dist)
        min_dist = np.min(np.stack(dists, axis=0), axis=0)
        return min_dist.astype(np.float32), None

    def export_config(self) -> dict[str, Any]:
        return {
            **self.cfg.model_dump(mode="json"),
            "label_map": self.label_map,
            "in_channels": self.in_channels,
        }

    def save(self, path: Path, extra: dict[str, Any] | None = None) -> Path:
        merged_extra = dict(extra or {})
        merged_extra["density_stats"] = {
            "class_means": self._class_means,
            "precision": self._precision,
            "gmm": self._gmm,
        }
        return super().save(path, extra=merged_extra)

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: dict[str, Any],
        map_location: str | torch.device = "cpu",
    ) -> CNNEmbeddingModel:
        raw = dict(checkpoint["arch_config"])
        label_map = {str(k): int(v) for k, v in raw.pop("label_map").items()}
        in_channels = int(raw.pop("in_channels", 1))
        cfg = CNNEmbeddingConfig.model_validate(raw)
        model = cls(cfg, label_map=label_map, in_channels=in_channels)
        model.load_state_dict(checkpoint["state_dict"])
        stats = checkpoint.get("density_stats") or {}
        model._class_means = stats.get("class_means")
        model._precision = stats.get("precision")
        model._gmm = stats.get("gmm")
        model.to(map_location)
        model.eval()
        return model
