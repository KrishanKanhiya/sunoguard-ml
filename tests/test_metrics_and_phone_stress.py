"""Tests for Stage C metrics, aggregations, phone degradations, and report generation."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from sunoguard.config import PhoneStressConfig
from sunoguard.evaluation.metrics import (
    aggregate_metrics_summary,
    arithmetic_mean,
    compute_binary_metrics,
    harmonic_mean,
)
from sunoguard.evaluation.phone_stress import apply_phone_degradations
from sunoguard.evaluation.report import generate_report


def test_metrics_perfect_and_partial_separation() -> None:
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    y_score = np.array([0.1, 0.2, 0.3, 0.4, 0.8, 0.9, 1.0, 1.1])
    gm = compute_binary_metrics(
        y_true,
        y_score,
        threshold=0.6,
        pauc_max_fpr=0.1,
        machine_type="valve",
        machine_id="id_00",
        snr_db=0,
    )
    assert gm.roc_auc == 1.0
    assert gm.partial_auc == 1.0
    assert gm.average_precision == 1.0
    assert gm.precision == 1.0
    assert gm.recall == 1.0
    assert gm.f1 == 1.0
    assert gm.fpr == 0.0
    assert gm.fnr == 0.0

    gm_imperfect = compute_binary_metrics(
        y_true,
        np.array([0.1, 0.7, 0.2, 0.3, 0.5, 0.8, 0.9, 1.0]),
        threshold=0.6,
        machine_type="valve",
        machine_id="id_02",
        snr_db=6,
    )
    assert 0.5 < gm_imperfect.roc_auc < 1.0
    assert gm_imperfect.fp == 1 and gm_imperfect.fn == 1

    agg = aggregate_metrics_summary([gm, gm_imperfect])
    assert agg["overall"]["roc_auc_arith_mean"] == arithmetic_mean(
        [gm.roc_auc, gm_imperfect.roc_auc]
    )
    assert agg["overall"]["roc_auc_harm_mean"] == harmonic_mean(
        [gm.roc_auc, gm_imperfect.roc_auc]
    )
    assert agg["overall"]["roc_auc_harm_mean"] <= agg["overall"]["roc_auc_arith_mean"]


def test_phone_stress_degradation_and_report_render(tmp_path: Path) -> None:
    t = np.arange(16000 * 2, dtype=np.float32) / 16000.0
    wav = 0.2 * np.sin(2.0 * np.pi * 500.0 * t)
    degraded = apply_phone_degradations(wav, 16000, PhoneStressConfig(), seed=42)
    assert degraded.shape == wav.shape
    assert np.all(np.isfinite(degraded))
    assert np.max(np.abs(degraded)) <= 0.8 + 1e-6

    eval_payload = {
        "model_type": "dense_ae",
        "granularity": "per_machine_id",
        "per_group_metrics": [
            compute_binary_metrics(
                np.array([0, 0, 1, 1]),
                np.array([0.1, 0.2, 0.9, 1.0]),
                threshold=0.5,
                machine_type="valve",
                machine_id="id_00",
                snr_db=0,
            ).to_dict()
        ],
        "aggregates": {
            "per_machine_type": {
                "valve": {
                    "roc_auc_arith_mean": 1.0,
                    "roc_auc_harm_mean": 1.0,
                    "pauc_arith_mean": 1.0,
                    "pauc_harm_mean": 1.0,
                    "ap_arith_mean": 1.0,
                    "f1_arith_mean": 1.0,
                }
            },
            "overall": {
                "roc_auc_arith_mean": 1.0,
                "roc_auc_harm_mean": 1.0,
                "pauc_arith_mean": 1.0,
                "pauc_harm_mean": 1.0,
                "ap_arith_mean": 1.0,
                "f1_arith_mean": 1.0,
            },
        },
        "footprints": [
            {
                "scope": "valve/id_00",
                "parameters": 1000,
                "checkpoint_size_mb": 0.1,
                "cpu_latency_10s_median_ms": 12.3,
                "cpu_latency_10s_p95_ms": 15.0,
            }
        ],
        "phone_stress": [
            {
                "scope": "valve/id_00",
                "auc_clean": 1.0,
                "auc_phone": 0.9,
                "auc_delta": -0.1,
                "fpr_clean": 0.0,
                "fpr_phone": 0.1,
                "normal_score_drift_pct": 12.5,
            }
        ],
        "cross_snr_study": [],
        "ablations": [],
        "worst_failures": [],
        "plots": {},
    }
    md_path, html_path = generate_report(eval_payload, tmp_path / "reports")
    assert md_path.exists() and html_path.exists()
    md_text = md_path.read_text(encoding="utf-8")
    assert "Recommended On-Site Calibration" in md_text
    assert "MIMII is a laboratory/factory-recorded benchmark" in md_text
