"""Reproducible PyTorch trainer with early stopping, AMP, MLflow, and JSON tracking."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import torch
import yaml
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau

from sunoguard.config import AppConfig
from sunoguard.data.dataset import MIMIIDataset, make_dataloader
from sunoguard.features.extractor import FeatureScaler
from sunoguard.models import build_model
from sunoguard.models.base import BaseAnomalyModel
from sunoguard.models.cnn_embedding import build_proxy_label_map
from sunoguard.training.scoring import CalibratedThresholds, score_clip_dataset
from sunoguard.utils.logging import get_logger
from sunoguard.utils.repro import get_environment_metadata, set_global_seed

logger = get_logger(__name__)


@dataclass
class TrainRunResult:
    """Summary of one completed training and calibration run."""

    scope: str
    granularity: str
    model_type: str
    run_dir: Path
    best_ckpt_path: Path
    last_ckpt_path: Path
    metrics_path: Path
    best_val_loss: float
    epochs_ran: int
    thresholds: CalibratedThresholds
    mlflow_run_id: str


def resolve_device(device_pref: str) -> torch.device:
    """Resolve PyTorch execution device and log CPU fallback when CUDA is absent."""
    if device_pref == "cuda":
        if not torch.cuda.is_available():
            logger.warning("CUDA requested but unavailable; falling back to CPU.")
            return torch.device("cpu")
        return torch.device("cuda")
    if device_pref == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    logger.info("CUDA unavailable; running in CPU-only mode (consider smaller batch sizes).")
    return torch.device("cpu")


def _validate_model_feature_compatibility(cfg: AppConfig) -> None:
    if cfg.model.type == "dense_ae" and cfg.features.representation != "frames":
        raise ValueError("Model 'dense_ae' requires features.representation='frames'")
    if cfg.model.type in ("conv_ae", "cnn_embedding") and cfg.features.representation != "patches":
        raise ValueError(f"Model '{cfg.model.type}' requires features.representation='patches'")


def _run_epoch(
    model: BaseAnomalyModel,
    loader: Any,
    device: torch.device,
    optimizer: AdamW | None,
    grad_clip_norm: float,
    scaler: torch.amp.GradScaler | None,
    use_amp: bool,
) -> float:
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    total_items = 0

    for batch_x, batch_meta in loader:
        batch_x = batch_x.to(device, non_blocking=False)
        bs = int(batch_x.shape[0])

        if is_train:
            assert optimizer is not None
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                loss = model.compute_loss(batch_x, batch_meta)
            if scaler is not None and use_amp:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                optimizer.step()
        else:
            with torch.no_grad(), torch.amp.autocast(device_type=device.type, enabled=use_amp):
                loss = model.compute_loss(batch_x, batch_meta)

        total_loss += float(loss.item()) * bs
        total_items += bs

    return total_loss / max(1, total_items)


class Trainer:
    """Trains unsupervised anomaly detectors per (machine_type, machine_id) or machine_type."""

    def __init__(self, cfg: AppConfig) -> None:
        self.cfg = cfg
        self.device = resolve_device(cfg.project.device)

    def train_scope(
        self,
        scope: str,
        shard_paths: dict[str, Path],
        manifest_hash: str,
    ) -> TrainRunResult:
        """Train, early-stop, calibrate thresholds, and log one model scope."""
        _validate_model_feature_compatibility(self.cfg)
        set_global_seed(self.cfg.project.seed, self.cfg.project.deterministic)

        scaler_path = shard_paths["scaler"]
        feat_scaler = FeatureScaler.load(scaler_path)

        train_ds = MIMIIDataset(
            shard_paths["train"],
            self.cfg,
            feat_scaler,
            is_train=True,
            clip_level=False,
            seed=self.cfg.project.seed,
        )
        val_ds = MIMIIDataset(
            shard_paths["val"],
            self.cfg,
            feat_scaler,
            is_train=False,
            clip_level=False,
            seed=self.cfg.project.seed,
        )
        val_clip_ds = MIMIIDataset(
            shard_paths["val"],
            self.cfg,
            feat_scaler,
            is_train=False,
            clip_level=True,
            seed=self.cfg.project.seed,
        )

        # Verify zero abnormal contamination in val_clip_ds used for calibration.
        if any(lbl != 0 for lbl in val_clip_ds.labels):
            raise ValueError(f"Validation shard for '{scope}' contains abnormal clips!")

        label_map: dict[str, int] | None = None
        if self.cfg.model.type == "cnn_embedding":
            label_map = build_proxy_label_map(
                train_ds.machine_ids,
                train_ds.snrs,
                self.cfg.model.cnn_embedding.proxy_target,
            )

        model = build_model(self.cfg, label_map=label_map).to(self.device)

        train_loader = make_dataloader(
            train_ds,
            batch_size=self.cfg.training.batch_size,
            shuffle=True,
            num_workers=self.cfg.project.num_workers,
            seed=self.cfg.project.seed,
        )
        val_loader = make_dataloader(
            val_ds,
            batch_size=self.cfg.training.batch_size,
            shuffle=False,
            num_workers=self.cfg.project.num_workers,
            seed=self.cfg.project.seed,
        )

        optimizer = AdamW(
            model.parameters(),
            lr=self.cfg.training.lr,
            weight_decay=self.cfg.training.weight_decay,
        )
        scheduler: CosineAnnealingLR | ReduceLROnPlateau | None = None
        if self.cfg.training.scheduler == "cosine":
            scheduler = CosineAnnealingLR(optimizer, T_max=max(1, self.cfg.training.epochs))
        elif self.cfg.training.scheduler == "plateau":
            scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

        use_amp = bool(self.cfg.training.use_amp and self.device.type == "cuda")
        grad_scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

        safe_scope = scope.replace("/", "__")
        run_dir = (
            self.cfg.paths.artifacts_dir
            / "runs"
            / self.cfg.training.granularity
            / self.cfg.model.type
            / safe_scope
        )
        run_dir.mkdir(parents=True, exist_ok=True)
        best_ckpt_path = run_dir / "best.pt"
        last_ckpt_path = run_dir / "last.pt"

        env_meta = get_environment_metadata()
        config_snapshot = self.cfg.model_dump(mode="json")
        (run_dir / "config_snapshot.yaml").write_text(
            yaml.safe_dump(config_snapshot, sort_keys=False),
            encoding="utf-8",
        )

        tracking_uri = self.cfg.paths.mlflow_tracking_uri
        if tracking_uri.startswith("file:"):
            os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
        elif tracking_uri.startswith("sqlite:///"):
            db_path = Path(tracking_uri.removeprefix("sqlite:///"))
            db_path.parent.mkdir(parents=True, exist_ok=True)
            tracking_uri = f"sqlite:///{db_path.resolve().as_posix()}"
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(f"{self.cfg.project.name}-{self.cfg.training.granularity}")

        best_val_loss = float("inf")
        patience_counter = 0
        history: list[dict[str, float]] = []
        t0 = time.perf_counter()

        with mlflow.start_run(run_name=f"{self.cfg.model.type}__{safe_scope}") as mlrun:
            mlflow.log_params(
                {
                    "scope": scope,
                    "granularity": self.cfg.training.granularity,
                    "model_type": self.cfg.model.type,
                    "seed": self.cfg.project.seed,
                    "config_hash": self.cfg.config_hash(),
                    "feature_hash": self.cfg.features.feature_hash(),
                    "manifest_hash": manifest_hash,
                    "git_hash": env_meta["git_hash"],
                    "param_count": model.parameter_count(),
                }
            )

            epochs_ran = 0
            for epoch in range(1, self.cfg.training.epochs + 1):
                epochs_ran = epoch
                if self.cfg.project.num_workers == 0:
                    train_batches: Any = train_ds.iter_batches(
                        batch_size=self.cfg.training.batch_size,
                        shuffle=True,
                        seed=self.cfg.project.seed + epoch,
                    )
                    val_batches: Any = val_ds.iter_batches(
                        batch_size=self.cfg.training.batch_size,
                        shuffle=False,
                        seed=self.cfg.project.seed,
                    )
                else:
                    train_batches = train_loader
                    val_batches = val_loader

                train_loss = _run_epoch(
                    model,
                    train_batches,
                    self.device,
                    optimizer,
                    self.cfg.training.grad_clip_norm,
                    grad_scaler,
                    use_amp,
                )
                val_loss = _run_epoch(
                    model,
                    val_batches,
                    self.device,
                    None,
                    self.cfg.training.grad_clip_norm,
                    None,
                    use_amp,
                )

                if isinstance(scheduler, CosineAnnealingLR):
                    scheduler.step()
                elif isinstance(scheduler, ReduceLROnPlateau):
                    scheduler.step(val_loss)

                history.append(
                    {"epoch": float(epoch), "train_loss": train_loss, "val_loss": val_loss}
                )
                mlflow.log_metrics({"train_loss": train_loss, "val_loss": val_loss}, step=epoch)
                logger.info(
                    "[%s] Epoch %d/%d | train_loss=%.5f | val_loss=%.5f",
                    scope,
                    epoch,
                    self.cfg.training.epochs,
                    train_loss,
                    val_loss,
                )

                if val_loss < best_val_loss - self.cfg.training.early_stopping_min_delta:
                    best_val_loss = val_loss
                    patience_counter = 0
                    model.save(
                        best_ckpt_path,
                        extra={
                            "scope": scope,
                            "granularity": self.cfg.training.granularity,
                            "best_val_loss": best_val_loss,
                            "epoch": epoch,
                            "scaler_path": str(scaler_path),
                            "config": config_snapshot,
                            "manifest_hash": manifest_hash,
                            "env_metadata": env_meta,
                        },
                    )
                else:
                    patience_counter += 1
                    if patience_counter >= self.cfg.training.early_stopping_patience:
                        logger.info(
                            "[%s] Early stopping at epoch %d (best_val_loss=%.6f)",
                            scope,
                            epoch,
                            best_val_loss,
                        )
                        break

            # Save last checkpoint before post-training density fitting.
            model.save(
                last_ckpt_path,
                extra={
                    "scope": scope,
                    "granularity": self.cfg.training.granularity,
                    "epoch": epochs_ran,
                    "scaler_path": str(scaler_path),
                    "config": config_snapshot,
                    "manifest_hash": manifest_hash,
                    "env_metadata": env_meta,
                },
            )

            # Reload best weights, fit optional post-training normal statistics, and calibrate.
            best_ckpt = torch.load(best_ckpt_path, map_location=self.device, weights_only=False)
            model = type(model).from_checkpoint(best_ckpt, map_location=self.device)

            train_eval_ds = MIMIIDataset(
                shard_paths["train"],
                self.cfg,
                feat_scaler,
                is_train=False,
                clip_level=False,
                seed=self.cfg.project.seed,
            )
            train_eval_loader = make_dataloader(
                train_eval_ds,
                batch_size=self.cfg.training.batch_size,
                shuffle=False,
                num_workers=self.cfg.project.num_workers,
                seed=self.cfg.project.seed,
            )
            model.fit_post_training(train_eval_loader, self.device)

            val_scores, _, _ = score_clip_dataset(
                model, val_clip_ds, self.cfg.scoring, self.device
            )
            thresholds = CalibratedThresholds.fit(val_scores, self.cfg.scoring.calibration)

            # Persist thresholds and density stats into best.pt
            model.save(
                best_ckpt_path,
                extra={
                    "scope": scope,
                    "granularity": self.cfg.training.granularity,
                    "best_val_loss": best_val_loss,
                    "epoch": best_ckpt.get("epoch", epochs_ran),
                    "scaler_path": str(scaler_path),
                    "thresholds": thresholds.to_dict(),
                    "config": config_snapshot,
                    "manifest_hash": manifest_hash,
                    "env_metadata": env_meta,
                },
            )

            elapsed_s = time.perf_counter() - t0
            metrics_payload: dict[str, Any] = {
                "scope": scope,
                "granularity": self.cfg.training.granularity,
                "model_type": self.cfg.model.type,
                "best_val_loss": best_val_loss,
                "epochs_ran": epochs_ran,
                "train_time_s": round(elapsed_s, 3),
                "parameter_count": model.parameter_count(),
                "thresholds": thresholds.to_dict(),
                "history": history,
                "config_hash": self.cfg.config_hash(),
                "feature_hash": self.cfg.features.feature_hash(),
                "manifest_hash": manifest_hash,
                "env_metadata": env_meta,
                "mlflow_run_id": mlrun.info.run_id,
            }
            metrics_path = run_dir / "metrics.json"
            metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

            mlflow.log_metrics(
                {
                    "best_val_loss": best_val_loss,
                    "warning_threshold": thresholds.warning_threshold,
                    "critical_threshold": thresholds.critical_threshold,
                    "train_time_s": elapsed_s,
                }
            )
            mlflow.log_artifact(str(metrics_path))
            mlflow.log_artifact(str(run_dir / "config_snapshot.yaml"))

            logger.info(
                "[%s] Training complete in %.2fs | best_val=%.6f | warn=%.4f | crit=%.4f",
                scope,
                elapsed_s,
                best_val_loss,
                thresholds.warning_threshold,
                thresholds.critical_threshold,
            )

            return TrainRunResult(
                scope=scope,
                granularity=self.cfg.training.granularity,
                model_type=self.cfg.model.type,
                run_dir=run_dir,
                best_ckpt_path=best_ckpt_path,
                last_ckpt_path=last_ckpt_path,
                metrics_path=metrics_path,
                best_val_loss=best_val_loss,
                epochs_ran=epochs_ran,
                thresholds=thresholds,
                mlflow_run_id=str(mlrun.info.run_id),
            )

    def train_all(
        self,
        feature_index: dict[str, dict[str, Path]],
        manifest_hash: str,
        scopes_filter: list[str] | None = None,
    ) -> list[TrainRunResult]:
        """Train models across all configured scopes (or filtered subset)."""
        results: list[TrainRunResult] = []
        target_scopes = sorted(feature_index.keys())
        if scopes_filter:
            allowed = set(scopes_filter)
            target_scopes = [s for s in target_scopes if s in allowed]
            if not target_scopes:
                raise ValueError(f"No scopes matched filter {scopes_filter}")

        for scope in target_scopes:
            results.append(self.train_scope(scope, feature_index[scope], manifest_hash))
        return results


def summarize_val_score_stats(scores: np.ndarray) -> dict[str, float]:
    """Compute basic descriptive stats for validation scores."""
    return {
        "mean": float(np.mean(scores)),
        "std": float(np.std(scores)),
        "p95": float(np.percentile(scores, 95)),
        "p99": float(np.percentile(scores, 99)),
    }
