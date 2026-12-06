"""Evaluation metrics for unsupervised anomaly detection (AUC, pAUC, AP, thresholded rates)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)

from sunoguard.training.scoring import classify_status


@dataclass
class GroupMetrics:
    """Complete metric suite for a single (machine_type, machine_id, snr_db) evaluation slice."""

    machine_type: str
    machine_id: str
    snr_db: int | str
    n_normal: int
    n_abnormal: int
    roc_auc: float
    partial_auc: float
    average_precision: float
    threshold: float
    precision: float
    recall: float
    f1: float
    fpr: float
    fnr: float
    tp: int
    fp: int
    tn: int
    fn: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_binary_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float,
    pauc_max_fpr: float = 0.1,
    machine_type: str = "all",
    machine_id: str = "all",
    snr_db: int | str = "all",
) -> GroupMetrics:
    """Compute ROC-AUC, pAUC, AP, and confusion/rate metrics at a calibrated threshold."""
    y_true_arr = np.asarray(y_true, dtype=np.int64).ravel()
    y_score_arr = np.asarray(y_score, dtype=np.float64).ravel()

    n_normal = int(np.sum(y_true_arr == 0))
    n_abnormal = int(np.sum(y_true_arr == 1))

    if n_normal == 0 or n_abnormal == 0:
        roc_auc = float("nan")
        partial_auc = float("nan")
        ap = float("nan")
    else:
        roc_auc = float(roc_auc_score(y_true_arr, y_score_arr))
        partial_auc = float(roc_auc_score(y_true_arr, y_score_arr, max_fpr=pauc_max_fpr))
        ap = float(average_precision_score(y_true_arr, y_score_arr))

    y_pred = np.asarray(
        [1 if classify_status(float(s), threshold) != "Healthy" else 0 for s in y_score_arr],
        dtype=np.int64,
    )
    cm = confusion_matrix(y_true_arr, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = (
        float(2.0 * precision * recall / (precision + recall))
        if (precision + recall) > 0
        else 0.0
    )
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0

    return GroupMetrics(
        machine_type=machine_type,
        machine_id=machine_id,
        snr_db=snr_db,
        n_normal=n_normal,
        n_abnormal=n_abnormal,
        roc_auc=roc_auc,
        partial_auc=partial_auc,
        average_precision=ap,
        threshold=float(threshold),
        precision=precision,
        recall=recall,
        f1=f1,
        fpr=fpr,
        fnr=fnr,
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
    )


def compute_roc_points(
    y_true: np.ndarray,
    y_score: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (fpr, tpr) arrays for ROC plotting."""
    fpr, tpr, _ = roc_curve(
        np.asarray(y_true, dtype=np.int64),
        np.asarray(y_score, dtype=np.float64),
    )
    return fpr, tpr


def arithmetic_mean(values: list[float]) -> float:
    """Compute arithmetic mean ignoring NaNs."""
    clean = [v for v in values if np.isfinite(v)]
    if not clean:
        return float("nan")
    return float(np.mean(clean))


def harmonic_mean(values: list[float], eps: float = 1e-8) -> float:
    """Compute harmonic mean ignoring NaNs with small epsilon guard."""
    clean = [max(float(v), eps) for v in values if np.isfinite(v)]
    if not clean:
        return float("nan")
    return float(len(clean) / np.sum([1.0 / v for v in clean]))


def aggregate_metrics_summary(rows: list[GroupMetrics]) -> dict[str, Any]:
    """Aggregate metrics per machine_type and overall via arithmetic & harmonic mean."""
    by_type: dict[str, list[GroupMetrics]] = {}
    for row in rows:
        by_type.setdefault(row.machine_type, []).append(row)

    per_machine_type: dict[str, dict[str, float]] = {}
    for m_type, items in sorted(by_type.items()):
        aucs = [x.roc_auc for x in items]
        paucs = [x.partial_auc for x in items]
        aps = [x.average_precision for x in items]
        f1s = [x.f1 for x in items]
        per_machine_type[m_type] = {
            "roc_auc_arith_mean": arithmetic_mean(aucs),
            "roc_auc_harm_mean": harmonic_mean(aucs),
            "pauc_arith_mean": arithmetic_mean(paucs),
            "pauc_harm_mean": harmonic_mean(paucs),
            "ap_arith_mean": arithmetic_mean(aps),
            "f1_arith_mean": arithmetic_mean(f1s),
        }

    all_aucs = [r.roc_auc for r in rows]
    all_paucs = [r.partial_auc for r in rows]
    all_aps = [r.average_precision for r in rows]
    all_f1s = [r.f1 for r in rows]

    return {
        "per_machine_type": per_machine_type,
        "overall": {
            "roc_auc_arith_mean": arithmetic_mean(all_aucs),
            "roc_auc_harm_mean": harmonic_mean(all_aucs),
            "pauc_arith_mean": arithmetic_mean(all_paucs),
            "pauc_harm_mean": harmonic_mean(all_paucs),
            "ap_arith_mean": arithmetic_mean(all_aps),
            "f1_arith_mean": arithmetic_mean(all_f1s),
        },
    }
