"""Controlled Phase 6 weak-scope study on MIMII 6 dB fan/id_00 and fan/id_04."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from sunoguard.config import CalibrationConfig, ScoringConfig, load_config
from sunoguard.data.dataset import MIMIIDataset
from sunoguard.data.splits import load_splits
from sunoguard.evaluation.evaluator import evaluate_all
from sunoguard.evaluation.metrics import compute_binary_metrics
from sunoguard.features.extractor import FeatureScaler, build_and_cache_features
from sunoguard.models import load_model_checkpoint
from sunoguard.training.scoring import CalibratedThresholds, score_clip_dataset
from sunoguard.training.trainer import Trainer
from sunoguard.utils.repro import set_global_seed

REPO_ROOT = Path(__file__).resolve().parents[1]
SCOPES = ["fan/id_00", "fan/id_04"]


def study_aggregation_on_v1_models() -> list[dict[str, Any]]:
    """Evaluate mean vs top_k(25%) vs top_k(10% v1.0.0) using Phase 3 best.pt & val_normal."""
    cfg = load_config(REPO_ROOT / "configs" / "fan_slider_6db_p3.yaml", seed=42)
    splits_payload = load_splits(cfg.paths.splits_dir)
    # Build/load index only for the 2 target fan scopes
    filtered_payload = dict(splits_payload)
    filtered_payload["per_machine_id"] = {
        k: v for k, v in splits_payload["per_machine_id"].items() if k in SCOPES
    }
    feature_index = build_and_cache_features(
        splits_payload=filtered_payload,
        data_root=cfg.paths.data_root,
        cache_dir=cfg.paths.cache_dir,
        artifacts_dir=cfg.paths.artifacts_dir,
        cfg=cfg.features,
        granularity="per_machine_id",
        force=False,
    )
    device = torch.device(
        "cuda" if cfg.project.device == "auto" and torch.cuda.is_available() else "cpu"
    )
    cal_cfg = CalibrationConfig(method="mean_std", n_std_warning=1.5, n_std_critical=3.0)
    runs_base = cfg.paths.artifacts_dir / "runs" / "per_machine_id" / "dense_ae"

    rows: list[dict[str, Any]] = []
    agg_variants = [
        ("v1_top_k_10pct", ScoringConfig(aggregation="top_k", top_k_percent=10.0)),
        ("top_k_25pct", ScoringConfig(aggregation="top_k", top_k_percent=25.0)),
        ("mean_all_frames", ScoringConfig(aggregation="mean", top_k_percent=10.0)),
    ]

    for scope in SCOPES:
        safe = scope.replace("/", "__")
        ckpt_path = runs_base / safe / "best.pt"
        model, ckpt = load_model_checkpoint(ckpt_path, map_location=device)
        scaler = FeatureScaler.load(Path(str(ckpt["scaler_path"])))
        val_ds = MIMIIDataset(
            feature_index[scope]["val"], cfg, scaler, is_train=False, clip_level=True
        )
        test_ds = MIMIIDataset(
            feature_index[scope]["test"], cfg, scaler, is_train=False, clip_level=True
        )
        _, m_id = scope.split("/")

        for variant_name, sc_cfg in agg_variants:
            val_scores, _, _ = score_clip_dataset(model, val_ds, sc_cfg, device)
            val_std_ratio = float(np.std(val_scores) / max(float(np.mean(val_scores)), 1e-12))
            thr = CalibratedThresholds.fit(val_scores, cal_cfg)

            test_scores, _, metas = score_clip_dataset(model, test_ds, sc_cfg, device)
            labels = np.array([int(m["label"]) for m in metas], dtype=np.int64)
            gm = compute_binary_metrics(
                labels,
                test_scores,
                threshold=thr.warning_threshold,
                machine_type="fan",
                machine_id=m_id,
                snr_db=6,
            )
            rows.append(
                {
                    "scope": scope,
                    "candidate": f"dense_ae_p3_{variant_name}",
                    "val_cv": round(val_std_ratio, 4),
                    "warning_threshold": round(thr.warning_threshold, 6),
                    "clean_roc_auc": round(gm.roc_auc, 4),
                    "clean_pauc": round(gm.partial_auc, 4),
                    "clean_f1": round(gm.f1, 4),
                    "clean_recall": round(gm.recall, 4),
                    "clean_fpr": round(gm.fpr, 4),
                }
            )
    return rows


def study_conv_ae_with_clip_dc() -> list[dict[str, Any]]:
    """Train ConvAutoencoder with clip_dc on fan/id_00 and fan/id_04 in isolated study dir."""
    study_root = REPO_ROOT / "artifacts" / "studies" / "phase6_weak_scope"
    cfg = load_config(
        REPO_ROOT / "configs" / "fan_slider_6db_p3.yaml",
        seed=42,
        overrides=[
            f"paths.cache_dir={(study_root / 'cache').as_posix()}",
            f"paths.artifacts_dir={(study_root / 'artifacts').as_posix()}",
            f"paths.reports_dir={(study_root / 'reports').as_posix()}",
            f"paths.mlflow_tracking_uri=sqlite:///{(study_root / 'mlruns.db').as_posix()}",
            "features.representation=patches",
            "features.patch_frames=64",
            "features.patch_hop_frames=32",
            "model.type=conv_ae",
            "training.batch_size=64",
            "training.epochs=50",
        ],
    )
    set_global_seed(42, deterministic=True)
    splits_payload = load_splits(cfg.paths.splits_dir)
    filtered_payload = dict(splits_payload)
    filtered_payload["per_machine_id"] = {
        k: v for k, v in splits_payload["per_machine_id"].items() if k in SCOPES
    }
    feature_index = build_and_cache_features(
        splits_payload=filtered_payload,
        data_root=cfg.paths.data_root,
        cache_dir=cfg.paths.cache_dir,
        artifacts_dir=cfg.paths.artifacts_dir,
        cfg=cfg.features,
        granularity="per_machine_id",
        force=False,
    )
    eval_json = (
        study_root / "reports" / "per_machine_id" / "conv_ae" / "evaluation_results.json"
    )
    if eval_json.exists():
        eval_res = json.loads(eval_json.read_text(encoding="utf-8"))
        metrics_map: dict[str, dict[str, Any]] = {}
        for sc in SCOPES:
            m_path = (
                study_root
                / "artifacts"
                / "runs"
                / "per_machine_id"
                / "conv_ae"
                / sc.replace("/", "__")
                / "metrics.json"
            )
            metrics_map[sc] = json.loads(m_path.read_text(encoding="utf-8"))
        run_items = [
            (sc, float(metrics_map[sc]["best_val_loss"]))
            for sc in SCOPES
        ]
    else:
        filtered_splits_dir = study_root / "splits"
        filtered_splits_dir.mkdir(parents=True, exist_ok=True)
        (filtered_splits_dir / "splits.json").write_text(
            json.dumps(filtered_payload), encoding="utf-8"
        )
        cfg.paths.splits_dir = filtered_splits_dir
        cfg.evaluation.run_phone_stress_test = True
        cfg.evaluation.run_cross_snr = False
        cfg.evaluation.run_ablations = False

        trainer = Trainer(cfg)
        train_summaries = trainer.train_all(
            feature_index,
            manifest_hash=str(splits_payload["manifest_hash"]),
            scopes_filter=SCOPES,
        )
        eval_res = evaluate_all(cfg, scope_filter=SCOPES)
        run_items = [(ts.scope, float(ts.best_val_loss)) for ts in train_summaries]

    rows: list[dict[str, Any]] = []
    by_group = {
        f"{g['machine_type']}/{g['machine_id']}": g
        for g in eval_res.get("per_group_metrics", [])
    }
    by_phone = {p["scope"]: p for p in eval_res.get("phone_stress", [])}
    for sc, best_val in run_items:
        ev = by_group.get(sc, {})
        ph = by_phone.get(sc, {})
        rows.append(
            {
                "scope": sc,
                "candidate": "conv_ae_clip_dc_seed42",
                "best_val_loss": round(best_val, 6),
                "clean_roc_auc": round(float(ev.get("roc_auc", float("nan"))), 4),
                "clean_pauc": round(float(ev.get("partial_auc", float("nan"))), 4),
                "clean_f1": round(float(ev.get("f1", float("nan"))), 4),
                "clean_recall": round(float(ev.get("recall", float("nan"))), 4),
                "clean_fpr": round(float(ev.get("fpr", float("nan"))), 4),
                "phone_auc": round(float(ph.get("auc_phone", float("nan"))), 4),
                "phone_drift_pct": ph.get("normal_score_drift_pct"),
            }
        )
    _ = torch.cuda.empty_cache() if torch.cuda.is_available() else None
    return rows


def main() -> None:
    agg_rows = study_aggregation_on_v1_models()
    conv_rows = study_conv_ae_with_clip_dc()
    out = {
        "scopes_studied": SCOPES,
        "aggregation_comparison": agg_rows,
        "conv_ae_clip_dc": conv_rows,
    }
    out_path = REPO_ROOT / "reports" / "phase6_weak_scope_study.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
