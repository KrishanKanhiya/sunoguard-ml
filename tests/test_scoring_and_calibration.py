"""Tests for top-k vs mean scoring, threshold calibration, health mapping, and RankEnsemble."""

from __future__ import annotations

import numpy as np

from sunoguard.config import CalibrationConfig, HealthMappingConfig
from sunoguard.models.ensemble import RankEnsemble
from sunoguard.training.scoring import (
    CalibratedThresholds,
    aggregate_unit_scores,
    score_to_health,
)


def test_top_k_more_sensitive_to_transient_fault_than_mean() -> None:
    # 100 frames: 95 normal (~0.1), 5 transient fault spike (~10.0)
    unit_scores = np.concatenate([np.full(95, 0.1), np.full(5, 10.0)])
    mean_score = aggregate_unit_scores(unit_scores, aggregation="mean")
    top10_score = aggregate_unit_scores(unit_scores, aggregation="top_k", top_k_percent=10.0)
    assert top10_score > mean_score * 5.0


def test_threshold_calibration_and_health_mapping() -> None:
    rng = np.random.default_rng(42)
    val_scores = rng.normal(loc=1.0, scale=0.1, size=200)

    t_pct = CalibratedThresholds.fit(
        val_scores,
        CalibrationConfig(method="percentile", percentile_warning=95.0, percentile_critical=99.0),
    )
    assert t_pct.critical_threshold >= t_pct.warning_threshold > t_pct.baseline_median

    t_std = CalibratedThresholds.fit(
        val_scores,
        CalibrationConfig(method="mean_std", n_std_warning=2.0, n_std_critical=3.5),
    )
    assert np.isclose(t_std.warning_threshold, t_std.baseline_mean + 2.0 * t_std.baseline_std)
    assert np.isclose(t_std.critical_threshold, t_std.baseline_mean + 3.5 * t_std.baseline_std)

    h_cfg = HealthMappingConfig(scale_alpha=1.5, healthy_min=70.0, warning_min=40.0)
    h_low, status_low = score_to_health(t_pct.baseline_median, t_pct, h_cfg)
    h_warn, status_warn = score_to_health(t_pct.warning_threshold, t_pct, h_cfg)
    h_crit, status_crit = score_to_health(t_pct.critical_threshold * 1.5, t_pct, h_cfg)

    assert h_low == 100.0 and status_low == "Healthy"
    assert status_warn in ("Warning", "Critical") and h_warn < h_low
    assert status_crit == "Critical" and h_crit < h_warn


def test_rank_ensemble_combines_scores_monotonically() -> None:
    val_ae = np.linspace(0.0, 1.0, 100)
    val_cnn = np.linspace(10.0, 20.0, 100)
    ens = RankEnsemble(val_ae, val_cnn, ae_weight=0.6, cnn_weight=0.4)

    low_scores = ens.combine(np.array([0.05]), np.array([10.5]))
    high_scores = ens.combine(np.array([2.0]), np.array([25.0]))
    assert 0.0 <= low_scores[0] < high_scores[0] <= 1.0
