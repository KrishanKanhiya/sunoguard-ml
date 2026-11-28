"""Headless matplotlib PNG exporters for waveforms, log-mel spectrograms, and error heatmaps."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def save_waveform_png(
    waveform: np.ndarray,
    sample_rate: int,
    out_path: Path,
    title: str = "Audio Waveform",
) -> Path:
    """Render mono waveform amplitude over time to a PNG file."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    times = np.arange(waveform.shape[0], dtype=np.float32) / float(sample_rate)

    fig, ax = plt.subplots(figsize=(10, 3), dpi=120)
    ax.plot(times, waveform, linewidth=0.6, color="#1f77b4")
    ax.set_title(title)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def save_log_mel_png(
    log_mel: np.ndarray,
    sample_rate: int,
    hop_length: int,
    out_path: Path,
    title: str = "Log-Mel Spectrogram",
) -> Path:
    """Render (n_mels, n_frames) log-mel spectrogram to a PNG file."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    duration_s = (log_mel.shape[1] * hop_length) / float(sample_rate)

    fig, ax = plt.subplots(figsize=(10, 4), dpi=120)
    img = ax.imshow(
        log_mel,
        origin="lower",
        aspect="auto",
        extent=(0.0, duration_s, 0.0, float(log_mel.shape[0])),
        cmap="magma",
    )
    ax.set_title(title)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Mel Bin")
    fig.colorbar(img, ax=ax, label="log10 Power / Norm")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def save_error_heatmap_png(
    log_mel: np.ndarray,
    frame_errors: np.ndarray,
    sample_rate: int,
    hop_length: int,
    out_path: Path,
    error_map_2d: np.ndarray | None = None,
    threshold: float | None = None,
    title: str = "Anomaly Reconstruction Error Heatmap",
) -> Path:
    """Render log-mel spectrogram alongside frame-level anomaly error curve/heatmap."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    duration_s = (log_mel.shape[1] * hop_length) / float(sample_rate)

    n_rows = 3 if error_map_2d is not None else 2
    height_ratios = [2, 2, 1.2] if error_map_2d is not None else [2, 1.2]
    fig, axes = plt.subplots(
        n_rows,
        1,
        figsize=(10, 6.5 if error_map_2d is not None else 5.0),
        dpi=120,
        gridspec_kw={"height_ratios": height_ratios},
        sharex=True,
    )

    ax_mel = axes[0]
    im_mel = ax_mel.imshow(
        log_mel,
        origin="lower",
        aspect="auto",
        extent=(0.0, duration_s, 0.0, float(log_mel.shape[0])),
        cmap="magma",
    )
    ax_mel.set_title(title)
    ax_mel.set_ylabel("Mel Bin")
    fig.colorbar(im_mel, ax=ax_mel, label="Mel")

    if error_map_2d is not None:
        ax_map = axes[1]
        im_err = ax_map.imshow(
            error_map_2d,
            origin="lower",
            aspect="auto",
            extent=(0.0, duration_s, 0.0, float(error_map_2d.shape[0])),
            cmap="inferno",
        )
        ax_map.set_ylabel("Mel Bin")
        ax_map.set_title("Per-Bin Reconstruction Error")
        fig.colorbar(im_err, ax=ax_map, label="MSE")
        ax_curve = axes[2]
    else:
        ax_curve = axes[1]

    err_times = np.linspace(0.0, duration_s, num=len(frame_errors), endpoint=True)
    ax_curve.plot(err_times, frame_errors, color="#d62728", linewidth=1.2, label="Frame Error")
    if threshold is not None:
        ax_curve.axhline(
            threshold,
            color="#ff7f0e",
            linestyle="--",
            linewidth=1.0,
            label=f"Threshold ({threshold:.4f})",
        )
    ax_curve.set_xlabel("Time (s)")
    ax_curve.set_ylabel("Score")
    ax_curve.grid(True, alpha=0.3)
    ax_curve.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path
