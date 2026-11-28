"""Weighted rank-average ensemble combining Autoencoder and CNN Embedding anomaly scores."""

from __future__ import annotations

import numpy as np


class RankEnsemble:
    """Combines two anomaly score streams via ECDF percentile rank averaging."""

    def __init__(
        self,
        val_scores_ae: np.ndarray,
        val_scores_cnn: np.ndarray,
        ae_weight: float = 0.5,
        cnn_weight: float = 0.5,
    ) -> None:
        total = ae_weight + cnn_weight
        if total <= 0:
            raise ValueError("Ensemble weights must sum to > 0")
        self.ae_weight = ae_weight / total
        self.cnn_weight = cnn_weight / total
        self.ref_ae = np.sort(np.asarray(val_scores_ae, dtype=np.float64))
        self.ref_cnn = np.sort(np.asarray(val_scores_cnn, dtype=np.float64))

    @staticmethod
    def _ecdf_rank(values: np.ndarray, sorted_ref: np.ndarray) -> np.ndarray:
        if sorted_ref.size == 0:
            return np.zeros_like(values, dtype=np.float64)
        idx = np.searchsorted(sorted_ref, values, side="right")
        return idx.astype(np.float64) / float(sorted_ref.size)

    def combine(self, scores_ae: np.ndarray, scores_cnn: np.ndarray) -> np.ndarray:
        """Return weighted rank-average anomaly scores in [0, 1]."""
        r_ae = self._ecdf_rank(np.asarray(scores_ae, dtype=np.float64), self.ref_ae)
        r_cnn = self._ecdf_rank(np.asarray(scores_cnn, dtype=np.float64), self.ref_cnn)
        return (self.ae_weight * r_ae + self.cnn_weight * r_cnn).astype(np.float32)
