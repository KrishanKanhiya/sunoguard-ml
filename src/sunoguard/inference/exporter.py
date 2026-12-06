"""Export trained SunoGuard models to TorchScript, ONNX, and model_card.json."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import torch
import torch.nn as nn

from sunoguard import __version__
from sunoguard.config import AppConfig
from sunoguard.features.extractor import FeatureScaler
from sunoguard.models import load_model_checkpoint
from sunoguard.models.cnn_embedding import CNNEmbeddingModel
from sunoguard.utils.logging import get_logger
from sunoguard.utils.repro import get_git_hash

logger = get_logger(__name__)


class _CNNEmbeddingWrapper(nn.Module):
    def __init__(self, model: CNNEmbeddingModel) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model.extract_embedding(x)


def _dummy_input_for_cfg(cfg: AppConfig) -> torch.Tensor:
    if cfg.features.representation == "frames":
        return torch.randn(2, cfg.features.n_mels * cfg.features.frame_stack, dtype=torch.float32)
    return torch.randn(2, 1, cfg.features.n_mels, cfg.features.patch_frames, dtype=torch.float32)


def export_scope(
    ckpt_path: Path,
    export_dir: Path,
    cfg: AppConfig,
    eval_metrics: dict[str, Any] | None = None,
) -> Path:
    """Export one checkpoint to TorchScript, optional ONNX, scaler, and model_card.json."""
    model, ckpt = load_model_checkpoint(ckpt_path, map_location="cpu")
    model.eval()
    export_dir.mkdir(parents=True, exist_ok=True)

    dummy = _dummy_input_for_cfg(cfg)

    ts_path: Path | None = None
    if cfg.export.torchscript:
        ts_path = export_dir / "model.ts.pt"
        traced = torch.jit.trace(model, dummy)
        traced.save(str(ts_path))

    onnx_path: Path | None = None
    if cfg.export.onnx:
        onnx_path = export_dir / "model.onnx"
        torch.onnx.export(
            model,
            (dummy,),
            str(onnx_path),
            input_names=["input"],
            output_names=["output"],
            dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
            opset_version=cfg.export.onnx_opset,
            dynamo=False,
        )
        onnx_model = onnx.load(str(onnx_path))
        onnx.checker.check_model(onnx_model)

    scaler_src = Path(str(ckpt["scaler_path"]))
    scaler = FeatureScaler.load(scaler_src)
    scaler_dst = export_dir / "scaler.json"
    scaler.save(scaler_dst)

    if isinstance(model, CNNEmbeddingModel):
        # Export embedding extractor and fitted density stats for Mahalanobis/GMM parity.
        emb_wrapper = _CNNEmbeddingWrapper(model)
        emb_wrapper.eval()
        torch.jit.trace(emb_wrapper, dummy).save(str(export_dir / "embeddings.ts.pt"))
        np.savez(
            export_dir / "cnn_density_stats.npz",
            class_means=model._class_means if model._class_means is not None else np.array([]),
            precision=model._precision if model._precision is not None else np.array([]),
        )
        if model._gmm is not None:
            np.savez(
                export_dir / "cnn_gmm_stats.npz",
                weights=model._gmm.weights_,
                means=model._gmm.means_,
                covariances=model._gmm.covariances_,
            )

    scope = str(ckpt.get("scope", "unknown"))
    if "/" in scope:
        machine_type, machine_id = scope.split("/", 1)
    else:
        machine_type, machine_id = scope, "all"

    thresholds = dict(ckpt.get("thresholds", {}))
    model_version = f"{cfg.model.type}-{scope.replace('/', '_')}-{cfg.config_hash()[:8]}"

    model_card: dict[str, Any] = {
        "machine_type": machine_type,
        "machine_id": machine_id,
        "scope": scope,
        "granularity": str(ckpt.get("granularity", cfg.training.granularity)),
        "model_type": cfg.model.type,
        "model_version": model_version,
        "model_hyperparams": model.export_config(),
        "artifacts": {
            "torchscript": ts_path.name if ts_path else None,
            "onnx": onnx_path.name if onnx_path else None,
            "scaler": scaler_dst.name,
            "checkpoint": str(ckpt_path),
        },
        "feature_config": cfg.features.model_dump(mode="json"),
        "normalization_stats": {
            "mean": scaler.mean,
            "std": scaler.std,
            "eps": scaler.eps,
            "n_train_clips": scaler.n_clips,
        },
        "threshold": thresholds,
        "scoring_config": cfg.scoring.model_dump(mode="json"),
        "score_to_health_mapping": {
            "formula": (
                "piecewise monotonic [0, 100] anchored at (baseline_median=100, "
                "warning_threshold=healthy_min, critical_threshold=warning_min) "
                "with Critical tail warning_min * exp(-scale_alpha * max(0, score - "
                "critical_threshold) / max(critical_threshold - baseline_median, 1e-8))"
            ),
            **cfg.scoring.health_mapping.model_dump(mode="json"),
        },
        "inference_config": cfg.inference.model_dump(mode="json"),
        "metrics": eval_metrics or {},
        "training_date": datetime.now(tz=UTC).isoformat(),
        "dataset_hash": str(ckpt.get("manifest_hash", "unknown")),
        "code_version": {
            "package_version": __version__,
            "git_hash": get_git_hash(),
        },
    }

    card_path = export_dir / "model_card.json"
    card_path.write_text(json.dumps(model_card, indent=2), encoding="utf-8")
    logger.info("Exported model bundle for %s -> %s", scope, export_dir)
    return card_path


def export_all_runs(
    cfg: AppConfig,
    scope_filter: list[str] | None = None,
) -> list[Path]:
    """Export all trained best.pt checkpoints for the configured model_type/granularity."""
    runs_base = cfg.paths.artifacts_dir / "runs" / cfg.training.granularity / cfg.model.type
    if not runs_base.exists():
        raise FileNotFoundError(f"No trained runs found under {runs_base}")

    eval_json = (
        cfg.paths.reports_dir
        / cfg.training.granularity
        / cfg.model.type
        / "evaluation_results.json"
    )
    eval_by_scope: dict[str, Any] = {}
    if eval_json.exists():
        eval_payload = json.loads(eval_json.read_text(encoding="utf-8"))
        for row in eval_payload.get("per_group_metrics", []):
            key = f"{row['machine_type']}/{row['machine_id']}"
            eval_by_scope.setdefault(key, []).append(row)

    exported_cards: list[Path] = []
    for run_dir in sorted(runs_base.iterdir()):
        if not run_dir.is_dir():
            continue
        ckpt_path = run_dir / "best.pt"
        if not ckpt_path.exists():
            continue
        ckpt_meta = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        scope = str(ckpt_meta.get("scope", run_dir.name))
        if scope_filter and scope not in set(scope_filter):
            continue

        export_dir = (
            cfg.paths.artifacts_dir
            / "exported"
            / cfg.training.granularity
            / cfg.model.type
            / run_dir.name
        )
        card = export_scope(
            ckpt_path=ckpt_path,
            export_dir=export_dir,
            cfg=cfg,
            eval_metrics={"per_snr": eval_by_scope.get(scope, [])},
        )
        exported_cards.append(card)

    return exported_cards
