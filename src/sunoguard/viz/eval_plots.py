"""Headless evaluation plotting utilities (ROC, score histograms, confusion matrices)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from sunoguard.evaluation.metrics import compute_roc_points


def save_roc_curves_png(
    curves: dict[str, tuple[np.ndarray, np.ndarray, float]],
    out_path: Path,
    title: str = "ROC Curves",
) -> Path:
    """Plot multiple ROC curves (label -> (y_true, y_score, auc)) to PNG."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 6), dpi=130)

    for label, (y_true, y_score, auc_val) in sorted(curves.items()):
        if len(set(y_true.tolist())) < 2:
            continue
        fpr, tpr = compute_roc_points(y_true, y_score)
        ax.plot(fpr, tpr, linewidth=1.6, label=f"{label} (AUC={auc_val:.3f})")

    ax.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", color="gray", linewidth=1.0, label="Chance")
    ax.axvline(0.1, linestyle=":", color="#d62728", linewidth=1.0, label="pAUC FPR=0.1")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def save_score_histogram_png(
    normal_scores: np.ndarray,
    abnormal_scores: np.ndarray,
    warning_threshold: float,
    critical_threshold: float,
    out_path: Path,
    title: str = "Anomaly Score Distribution (Normal vs Abnormal)",
) -> Path:
    """Plot normal vs abnormal score distributions with calibrated threshold lines."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=130)

    bins = 25
    if normal_scores.size > 0:
        ax.hist(normal_scores, bins=bins, alpha=0.6, color="#2ca02c", label="Normal", density=True)
    if abnormal_scores.size > 0:
        ax.hist(
            abnormal_scores,
            bins=bins,
            alpha=0.6,
            color="#d62728",
            label="Abnormal",
            density=True,
        )

    ax.axvline(
        warning_threshold,
        color="#ff7f0e",
        linestyle="--",
        linewidth=1.5,
        label=f"Warning ({warning_threshold:.4f})",
    )
    ax.axvline(
        critical_threshold,
        color="#9467bd",
        linestyle="-.",
        linewidth=1.5,
        label=f"Critical ({critical_threshold:.4f})",
    )
    ax.set_xlabel("Clip Anomaly Score")
    ax.set_ylabel("Density")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def save_confusion_matrix_png(
    tn: int,
    fp: int,
    fn: int,
    tp: int,
    out_path: Path,
    title: str = "Confusion Matrix at Calibrated Warning Threshold",
) -> Path:
    """Plot 2x2 confusion matrix PNG."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mat = np.array([[tn, fp], [fn, tp]], dtype=np.int64)
    fig, ax = plt.subplots(figsize=(5, 4.5), dpi=130)
    im = ax.imshow(mat, cmap="Blues")
    fig.colorbar(im, ax=ax)

    labels = ["Normal (0)", "Abnormal (1)"]
    ax.set_xticks([0, 1], labels=labels)
    ax.set_yticks([0, 1], labels=labels)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(title)

    max_val = int(np.max(mat))
    thresh = max_val / 2.0 if max_val > 0 else 0.5
    for i in range(2):
        for j in range(2):
            color = "white" if mat[i, j] > thresh else "black"
            ax.text(j, i, str(mat[i, j]), ha="center", va="center", color=color, fontsize=13)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path
