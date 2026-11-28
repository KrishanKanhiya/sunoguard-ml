"""Stage C evaluation, robustness studies, and reporting."""

from sunoguard.evaluation.metrics import (
    GroupMetrics,
    aggregate_metrics_summary,
    arithmetic_mean,
    compute_binary_metrics,
    harmonic_mean,
)
from sunoguard.evaluation.phone_stress import apply_phone_degradations
from sunoguard.evaluation.report import generate_report

__all__ = [
    "GroupMetrics",
    "aggregate_metrics_summary",
    "apply_phone_degradations",
    "arithmetic_mean",
    "compute_binary_metrics",
    "generate_report",
    "harmonic_mean",
]
