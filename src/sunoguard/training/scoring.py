"""Clip-level anomaly scoring, validation-normal threshold calibration, and 0-100 health mapping."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from sunoguard.config import CalibrationConfig, HealthMappingConfig, ScoringConfig

if TYPE_CHECKING:
    import torch

    from sunoguard.data.dataset import MIMIIDataset
    from sunoguard.models.base import BaseAnomalyModel


def aggregate_unit_scores(
    unit_scores: np.ndarray,
    aggregation: str = "top_k",
    top_k_percent: float = 10.0,
) -> float:
    """Aggregate frame/patch scores into one clip-level anomaly score.

    Using ``top_k`` (mean of highest k% unit scores) preserves sensitivity to
    brief transient faults inside longer recordings.
    """
    arr = np.asarray(unit_scores, dtype=np.float64).ravel()
    if arr.size == 0:
        raise ValueError("Cannot aggregate empty unit_scores array")
    if aggregation == "mean":
        return float(np.mean(arr))
    if aggregation == "top_k":
        k = max(1, int(np.ceil(arr.size * (top_k_percent / 100.0))))
        top_vals = np.sort(arr)[-k:]
        return float(np.mean(top_vals))
    raise ValueError(f"Unsupported scoring aggregation '{aggregation}'")


@dataclass
class CalibratedThresholds:
    """Normal-only threshold calibration parameters stored alongside a trained model."""

    method: str
    baseline_mean: float
    baseline_std: float
    baseline_median: float
    warning_threshold: float
    critical_threshold: float
    n_val_clips: int

    @classmethod
    def fit(cls, val_normal_scores: np.ndarray, cfg: CalibrationConfig) -> CalibratedThresholds:
        """Calibrate warning and critical thresholds strictly from validation-normal scores."""
        scores = np.asarray(val_normal_scores, dtype=np.float64).ravel()
        if scores.size == 0:
            raise ValueError("Cannot calibrate thresholds on empty validation scores")

        mean = float(np.mean(scores))
        std = float(np.std(scores))
        median = float(np.median(scores))

        if cfg.method == "percentile":
            warn_t = float(np.percentile(scores, cfg.percentile_warning))
            crit_t = float(np.percentile(scores, cfg.percentile_critical))
        elif cfg.method == "mean_std":
            warn_t = mean + cfg.n_std_warning * std
            crit_t = mean + cfg.n_std_critical * std
        else:
            raise ValueError(f"Unsupported calibration method '{cfg.method}'")

        if crit_t < warn_t:
            crit_t = warn_t

        return cls(
            method=cfg.method,
            baseline_mean=mean,
            baseline_std=std,
            baseline_median=median,
            warning_threshold=warn_t,
            critical_threshold=crit_t,
            n_val_clips=int(scores.size),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CalibratedThresholds:
        return cls(**data)


def classify_status(
    anomaly_score: float,
    warning_threshold: float,
    critical_threshold: float | None = None,
) -> Literal["Healthy", "Warning", "Critical"]:
    """Single source of truth for Healthy / Warning / Critical status classification."""
    score = float(anomaly_score)
    if critical_threshold is not None and score >= float(critical_threshold):
        return "Critical"
    if score >= float(warning_threshold):
        return "Warning"
    return "Healthy"


def score_to_health(
    anomaly_score: float,
    thresholds: CalibratedThresholds,
    mapping_cfg: HealthMappingConfig,
) -> tuple[float, Literal["Healthy", "Warning", "Critical"]]:
    """Map raw anomaly score to a monotonic 0-100 health score anchored to status boundaries.

    Status is decided strictly by ``classify_status()`` (never by health alone):
      - Healthy  (score < warning):              health in [healthy_min, 100]
      - Warning  (warning <= score < critical):  health in [warning_min, healthy_min]
      - Critical (score >= critical):            health in [0, warning_min]
    """
    score = float(anomaly_score)
    status = classify_status(
        score,
        warning_threshold=thresholds.warning_threshold,
        critical_threshold=thresholds.critical_threshold,
    )
    baseline = thresholds.baseline_median
    warn_t = thresholds.warning_threshold
    crit_t = max(warn_t, thresholds.critical_threshold)

    if status == "Healthy":
        if score <= baseline or warn_t <= baseline:
            health = 100.0
        else:
            frac = (score - baseline) / (warn_t - baseline)
            health = 100.0 - (100.0 - mapping_cfg.healthy_min) * frac
    elif status == "Warning":
        if crit_t <= warn_t:
            health = mapping_cfg.healthy_min
        else:
            frac = (score - warn_t) / (crit_t - warn_t)
            health = (
                mapping_cfg.healthy_min
                - (mapping_cfg.healthy_min - mapping_cfg.warning_min) * frac
            )
    else:
        denom = max(crit_t - baseline, 1e-8)
        excess = max(0.0, score - crit_t) / denom
        health = mapping_cfg.warning_min * float(np.exp(-mapping_cfg.scale_alpha * excess))

    health = float(np.clip(health, 0.0, 100.0))
    return round(health, 2), status


def score_clip_dataset(
    model: BaseAnomalyModel,
    clip_dataset: MIMIIDataset,
    scoring_cfg: ScoringConfig,
    device: torch.device,
) -> tuple[np.ndarray, list[np.ndarray], list[dict[str, Any]]]:
    """Score every clip in a clip-level dataset and return aggregated clip scores."""
    import torch

    if not clip_dataset.clip_level:
        raise ValueError("score_clip_dataset requires MIMIIDataset(..., clip_level=True)")

    with torch.no_grad():
        model.eval()
        clip_scores: list[float] = []
        unit_score_list: list[np.ndarray] = []
        metas: list[dict[str, Any]] = []

        for idx in range(len(clip_dataset)):
            units, meta = clip_dataset[idx]
            unit_scores, _ = model.score_units(units.to(device))
            agg_score = aggregate_unit_scores(
                unit_scores,
                aggregation=scoring_cfg.aggregation,
                top_k_percent=scoring_cfg.top_k_percent,
            )
            clip_scores.append(agg_score)
            unit_score_list.append(unit_scores)
            metas.append(meta)

    return np.asarray(clip_scores, dtype=np.float32), unit_score_list, metas
