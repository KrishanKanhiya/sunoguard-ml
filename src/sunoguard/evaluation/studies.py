"""Cross-SNR robustness study and ablation experiment runners."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import torch

from sunoguard.config import AppConfig
from sunoguard.data.dataset import MIMIIDataset
from sunoguard.data.splits import make_splits
from sunoguard.evaluation.metrics import compute_binary_metrics
from sunoguard.features.extractor import FeatureScaler, build_and_cache_features
from sunoguard.models import load_model_checkpoint
from sunoguard.training.scoring import score_clip_dataset
from sunoguard.training.trainer import Trainer


def run_cross_snr_study(
    base_cfg: AppConfig,
    manifest_df: Any,
    scope_filter: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Train on each single SNR and on mixed SNRs, then evaluate across all SNRs."""
    valid_df = (
        manifest_df[manifest_df["is_valid"]].copy()
        if "is_valid" in manifest_df
        else manifest_df
    )
    snrs = sorted({int(s) for s in valid_df["snr_db"].unique().tolist()})
    if len(snrs) < 2:
        return []

    study_rows: list[dict[str, Any]] = []
    regimes: list[tuple[str, list[int]]] = [(f"{s}dB", [s]) for s in snrs] + [("mixed", snrs)]

    for regime_name, train_snrs in regimes:
        sub_cfg = copy.deepcopy(base_cfg)
        sub_root = base_cfg.paths.artifacts_dir / "studies" / "cross_snr" / regime_name
        sub_cfg.paths.splits_dir = sub_root / "splits"
        sub_cfg.paths.cache_dir = sub_root / "cache"
        sub_cfg.paths.artifacts_dir = sub_root / "artifacts"

        # Filter training/val rows to train_snrs; keep all SNRs in test for cross-SNR eval.
        train_snr_df = valid_df[valid_df["snr_db"].isin(train_snrs)].copy()
        splits_train = make_splits(
            train_snr_df,
            base_cfg.paths.manifest_path,
            sub_cfg.paths.splits_dir,
            sub_cfg.data.split,
            seed=sub_cfg.project.seed,
        )
        full_splits = make_splits(
            valid_df,
            base_cfg.paths.manifest_path,
            sub_root / "splits_full",
            sub_cfg.data.split,
            seed=sub_cfg.project.seed,
        )

        # Replace test set with all-SNR test records not overlapping train/val hashes
        for scope, sdict in splits_train[sub_cfg.training.granularity].items():
            used_hashes = {r["file_hash"] for r in sdict["train"]} | {
                r["file_hash"] for r in sdict["val"]
            }
            sdict["test"] = [
                r
                for r in full_splits[sub_cfg.training.granularity][scope]["test"]
                if r["file_hash"] not in used_hashes
            ]

        feat_index = build_and_cache_features(
            splits_train,
            base_cfg.paths.data_root,
            sub_cfg.paths.cache_dir,
            sub_cfg.paths.artifacts_dir,
            sub_cfg.features,
            granularity=sub_cfg.training.granularity,
            force=True,
        )
        trainer = Trainer(sub_cfg)
        runs = trainer.train_all(
            feat_index,
            manifest_hash=str(splits_train.get("manifest_hash", "cross_snr")),
            scopes_filter=scope_filter,
        )

        for run in runs:
            model, ckpt = load_model_checkpoint(run.best_ckpt_path)
            scaler = FeatureScaler.load(Path(str(ckpt["scaler_path"])))
            test_ds = MIMIIDataset(
                feat_index[run.scope]["test"],
                sub_cfg,
                scaler,
                is_train=False,
                clip_level=True,
            )
            scores, _, metas = score_clip_dataset(
                model, test_ds, sub_cfg.scoring, torch.device("cpu")
            )
            labels = np.array([int(m["label"]) for m in metas])
            test_snrs_arr = np.array([int(m["snr_db"]) for m in metas])

            for t_snr in snrs:
                mask = test_snrs_arr == t_snr
                if not np.any(mask):
                    continue
                gm = compute_binary_metrics(
                    labels[mask],
                    scores[mask],
                    threshold=run.thresholds.warning_threshold,
                    pauc_max_fpr=sub_cfg.evaluation.pauc_max_fpr,
                    machine_type=run.scope.split("/")[0],
                    machine_id=run.scope.split("/")[1] if "/" in run.scope else "all",
                    snr_db=t_snr,
                )
                study_rows.append(
                    {
                        "train_snr_regime": regime_name,
                        "test_snr_db": t_snr,
                        "scope": run.scope,
                        "roc_auc": gm.roc_auc,
                        "partial_auc": gm.partial_auc,
                        "average_precision": gm.average_precision,
                        "f1": gm.f1,
                    }
                )
    return study_rows


def run_ablation_suite(
    base_cfg: AppConfig,
    splits_payload: dict[str, Any],
    scope_filter: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Run controlled ablations: augmentation on/off, top-k vs mean, bottleneck size, model type."""
    variants: list[tuple[str, dict[str, Any]]] = [
        ("baseline_dense_topk_aug", {}),
        ("no_augmentation", {"augmentation.enabled": False}),
        ("mean_scoring", {"scoring.aggregation": "mean"}),
        ("bottleneck_32", {"model.dense_ae.bottleneck_dim": 32}),
        (
            "conv_ae_patches",
            {"model.type": "conv_ae", "features.representation": "patches"},
        ),
    ]

    results_table: list[dict[str, Any]] = []
    for name, patch in variants:
        cfg = copy.deepcopy(base_cfg)
        for dot_key, val in patch.items():
            parts = dot_key.split(".")
            obj: Any = cfg
            for p in parts[:-1]:
                obj = getattr(obj, p)
            setattr(obj, parts[-1], val)

        ab_root = base_cfg.paths.artifacts_dir / "studies" / "ablations" / name
        cfg.paths.cache_dir = ab_root / "cache"
        cfg.paths.artifacts_dir = ab_root / "artifacts"

        feat_index = build_and_cache_features(
            splits_payload,
            base_cfg.paths.data_root,
            cfg.paths.cache_dir,
            cfg.paths.artifacts_dir,
            cfg.features,
            granularity=cfg.training.granularity,
            force=True,
        )
        trainer = Trainer(cfg)
        runs = trainer.train_all(
            feat_index,
            manifest_hash=str(splits_payload.get("manifest_hash", "ablation")),
            scopes_filter=scope_filter,
        )

        aucs: list[float] = []
        paucs: list[float] = []
        for run in runs:
            model, ckpt = load_model_checkpoint(run.best_ckpt_path)
            scaler = FeatureScaler.load(Path(str(ckpt["scaler_path"])))
            test_ds = MIMIIDataset(
                feat_index[run.scope]["test"],
                cfg,
                scaler,
                is_train=False,
                clip_level=True,
            )
            scores, _, metas = score_clip_dataset(model, test_ds, cfg.scoring, torch.device("cpu"))
            labels = np.array([int(m["label"]) for m in metas])
            gm = compute_binary_metrics(
                labels,
                scores,
                threshold=run.thresholds.warning_threshold,
                pauc_max_fpr=cfg.evaluation.pauc_max_fpr,
            )
            if np.isfinite(gm.roc_auc):
                aucs.append(gm.roc_auc)
            if np.isfinite(gm.partial_auc):
                paucs.append(gm.partial_auc)

        results_table.append(
            {
                "ablation": name,
                "model_type": cfg.model.type,
                "representation": cfg.features.representation,
                "augmentation": cfg.augmentation.enabled,
                "scoring": cfg.scoring.aggregation,
                "mean_roc_auc": float(np.mean(aucs)) if aucs else float("nan"),
                "mean_pauc": float(np.mean(paucs)) if paucs else float("nan"),
            }
        )
    return results_table
