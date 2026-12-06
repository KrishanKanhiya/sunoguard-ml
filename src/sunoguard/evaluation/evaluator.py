"""Full Stage C evaluation orchestrator: per-(type, id, SNR) metrics, stress tests, latency."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from sunoguard.config import AppConfig
from sunoguard.data.dataset import MIMIIDataset
from sunoguard.data.manifest import load_manifest
from sunoguard.data.splits import load_splits
from sunoguard.evaluation.metrics import (
    GroupMetrics,
    aggregate_metrics_summary,
    compute_binary_metrics,
)
from sunoguard.evaluation.phone_stress import apply_phone_degradations
from sunoguard.evaluation.studies import run_ablation_suite, run_cross_snr_study
from sunoguard.features.extractor import (
    FeatureExtractor,
    FeatureScaler,
    build_and_cache_features,
    load_mono_audio,
)
from sunoguard.models import load_model_checkpoint
from sunoguard.training.scoring import (
    CalibratedThresholds,
    aggregate_unit_scores,
    classify_status,
    score_clip_dataset,
)
from sunoguard.utils.logging import get_logger
from sunoguard.viz.eval_plots import (
    save_confusion_matrix_png,
    save_roc_curves_png,
    save_score_histogram_png,
)
from sunoguard.viz.plots import save_error_heatmap_png

logger = get_logger(__name__)


def benchmark_cpu_latency_ms(
    model: Any,
    cfg: AppConfig,
    n_warmup: int = 3,
    n_runs: int = 10,
) -> tuple[float, float]:
    """Measure median and p95 CPU inference latency (ms) for a synthetic 10s clip."""
    cpu_model = model.to(torch.device("cpu"))
    cpu_model.eval()
    extractor = FeatureExtractor(cfg.features)
    dummy_wav = np.zeros(cfg.features.sample_rate * 10, dtype=np.float32)
    dummy_mel = extractor.extract_log_mel(dummy_wav)
    dummy_units = torch.from_numpy(extractor.to_model_inputs(dummy_mel))

    with torch.no_grad():
        for _ in range(n_warmup):
            _ = cpu_model.score_units(dummy_units)

        times_ms: list[float] = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            units = torch.from_numpy(
                extractor.to_model_inputs(extractor.extract_log_mel(dummy_wav))
            )
            _ = cpu_model.score_units(units)
            times_ms.append((time.perf_counter() - t0) * 1000.0)

    return float(np.median(times_ms)), float(np.percentile(times_ms, 95))


def evaluate_all(
    cfg: AppConfig,
    scope_filter: list[str] | None = None,
) -> dict[str, Any]:
    """Evaluate all trained runs for the configured model_type and granularity."""
    splits_payload = load_splits(cfg.paths.splits_dir)
    feature_index = build_and_cache_features(
        splits_payload=splits_payload,
        data_root=cfg.paths.data_root,
        cache_dir=cfg.paths.cache_dir,
        artifacts_dir=cfg.paths.artifacts_dir,
        cfg=cfg.features,
        granularity=cfg.training.granularity,
        force=False,
    )

    runs_base = cfg.paths.artifacts_dir / "runs" / cfg.training.granularity / cfg.model.type
    if not runs_base.exists():
        raise FileNotFoundError(f"No trained runs found under {runs_base}")

    eval_out_dir = cfg.paths.reports_dir / cfg.training.granularity / cfg.model.type
    assets_dir = eval_out_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cpu")
    group_rows: list[GroupMetrics] = []
    phone_rows: list[dict[str, Any]] = []
    model_footprints: list[dict[str, Any]] = []
    worst_failures: list[dict[str, Any]] = []
    roc_curves: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}

    all_normal_scores: list[float] = []
    all_abnormal_scores: list[float] = []
    total_tn = total_fp = total_fn = total_tp = 0
    rep_warn_t = 0.0
    rep_crit_t = 0.0

    target_scopes = sorted(feature_index.keys())
    if scope_filter:
        allowed = set(scope_filter)
        target_scopes = [s for s in target_scopes if s in allowed]

    for scope in target_scopes:
        safe_scope = scope.replace("/", "__")
        ckpt_path = runs_base / safe_scope / "best.pt"
        if not ckpt_path.exists():
            logger.warning("Skipping %s: checkpoint not found at %s", scope, ckpt_path)
            continue

        model, ckpt = load_model_checkpoint(ckpt_path, map_location=device)
        thresholds = CalibratedThresholds.from_dict(ckpt["thresholds"])
        rep_warn_t = thresholds.warning_threshold
        rep_crit_t = thresholds.critical_threshold
        scaler = FeatureScaler.load(Path(str(ckpt["scaler_path"])))
        extractor = FeatureExtractor(cfg.features, scaler=scaler)

        test_ds = MIMIIDataset(
            feature_index[scope]["test"],
            cfg,
            scaler,
            is_train=False,
            clip_level=True,
        )
        scores, unit_scores_list, metas = score_clip_dataset(model, test_ds, cfg.scoring, device)
        labels = np.array([int(m["label"]) for m in metas], dtype=np.int64)
        snrs = np.array([int(m["snr_db"]) for m in metas], dtype=np.int64)
        m_ids = [str(m["machine_id"]) for m in metas]
        m_type = scope.split("/")[0]

        all_normal_scores.extend(scores[labels == 0].tolist())
        all_abnormal_scores.extend(scores[labels == 1].tolist())

        # Per-(machine_type, machine_id, snr_db) metrics
        for mid in sorted(set(m_ids)):
            for snr in sorted(set(snrs.tolist())):
                mask = np.array(
                    [m == mid and s == snr for m, s in zip(m_ids, snrs, strict=True)],
                    dtype=bool,
                )
                if not np.any(mask):
                    continue
                gm = compute_binary_metrics(
                    labels[mask],
                    scores[mask],
                    threshold=thresholds.warning_threshold,
                    pauc_max_fpr=cfg.evaluation.pauc_max_fpr,
                    machine_type=m_type,
                    machine_id=mid,
                    snr_db=int(snr),
                )
                group_rows.append(gm)
                total_tn += gm.tn
                total_fp += gm.fp
                total_fn += gm.fn
                total_tp += gm.tp

        overall_scope_gm = compute_binary_metrics(
            labels,
            scores,
            threshold=thresholds.warning_threshold,
            pauc_max_fpr=cfg.evaluation.pauc_max_fpr,
            machine_type=m_type,
            machine_id=scope,
            snr_db="all",
        )
        if np.isfinite(overall_scope_gm.roc_auc):
            roc_curves[scope] = (labels, scores, overall_scope_gm.roc_auc)

        # Latency and footprint
        med_ms, p95_ms = benchmark_cpu_latency_ms(model, cfg)
        ckpt_size_mb = ckpt_path.stat().st_size / (1024.0 * 1024.0)
        model_footprints.append(
            {
                "scope": scope,
                "parameters": model.parameter_count(),
                "checkpoint_size_mb": round(ckpt_size_mb, 4),
                "cpu_latency_10s_median_ms": round(med_ms, 2),
                "cpu_latency_10s_p95_ms": round(p95_ms, 2),
            }
        )

        # Worst-case failure examples (highest-scoring FP & lowest-scoring FN)
        fp_indices = [
            i
            for i in range(len(metas))
            if labels[i] == 0
            and classify_status(
                float(scores[i]),
                thresholds.warning_threshold,
                thresholds.critical_threshold,
            )
            != "Healthy"
        ]
        fn_indices = [
            i
            for i in range(len(metas))
            if labels[i] == 1
            and classify_status(
                float(scores[i]),
                thresholds.warning_threshold,
                thresholds.critical_threshold,
            )
            == "Healthy"
        ]
        worst_candidates: list[tuple[str, int]] = []
        if fp_indices:
            worst_fp = max(fp_indices, key=lambda idx: float(scores[idx]))
            worst_candidates.append(("false_positive", worst_fp))
        if fn_indices:
            worst_fn = min(fn_indices, key=lambda idx: float(scores[idx]))
            worst_candidates.append(("false_negative", worst_fn))

        for kind, idx in worst_candidates:
            mel_norm = test_ds.log_mels[idx].numpy()
            out_png = assets_dir / f"failure_{safe_scope}_{kind}_{idx}.png"
            save_error_heatmap_png(
                log_mel=mel_norm,
                frame_errors=unit_scores_list[idx],
                sample_rate=cfg.features.sample_rate,
                hop_length=cfg.features.hop_length,
                out_path=out_png,
                threshold=thresholds.warning_threshold,
                title=(
                    f"{scope} | {kind} | "
                    f"score={scores[idx]:.4f} vs thr={thresholds.warning_threshold:.4f}"
                ),
            )
            worst_failures.append(
                {
                    "scope": scope,
                    "kind": kind,
                    "path": metas[idx]["path"],
                    "score": float(scores[idx]),
                    "threshold": float(thresholds.warning_threshold),
                    "png_path": str(out_png),
                }
            )

        # Smartphone-domain stress test
        if cfg.evaluation.run_phone_stress_test:
            phone_scores: list[float] = []
            for idx, meta in enumerate(metas):
                wav_path = cfg.paths.data_root / str(meta["path"])
                if not wav_path.exists():
                    continue
                wav = load_mono_audio(
                    wav_path,
                    target_sr=cfg.features.sample_rate,
                    channel=cfg.features.default_channel,
                )
                degraded = apply_phone_degradations(
                    wav,
                    cfg.features.sample_rate,
                    cfg.evaluation.phone_stress,
                    seed=cfg.project.seed + idx,
                )
                mel_deg = extractor.normalize(extractor.extract_log_mel(degraded))
                units_deg = torch.from_numpy(extractor.to_model_inputs(mel_deg))
                u_scores, _ = model.score_units(units_deg)
                phone_scores.append(
                    aggregate_unit_scores(
                        u_scores,
                        aggregation=cfg.scoring.aggregation,
                        top_k_percent=cfg.scoring.top_k_percent,
                    )
                )
            if len(phone_scores) == len(scores):
                p_arr = np.asarray(phone_scores, dtype=np.float32)
                gm_phone = compute_binary_metrics(
                    labels,
                    p_arr,
                    threshold=thresholds.warning_threshold,
                    pauc_max_fpr=cfg.evaluation.pauc_max_fpr,
                    machine_type=m_type,
                    machine_id=scope,
                    snr_db="phone_stress",
                )
                norm_mask = labels == 0
                clean_norm_mean = float(np.mean(scores[norm_mask])) if np.any(norm_mask) else 0.0
                phone_norm_mean = float(np.mean(p_arr[norm_mask])) if np.any(norm_mask) else 0.0
                drift_pct = (
                    ((phone_norm_mean - clean_norm_mean) / max(abs(clean_norm_mean), 1e-8)) * 100.0
                )
                phone_rows.append(
                    {
                        "scope": scope,
                        "auc_clean": overall_scope_gm.roc_auc,
                        "auc_phone": gm_phone.roc_auc,
                        "auc_delta": gm_phone.roc_auc - overall_scope_gm.roc_auc,
                        "fpr_clean": overall_scope_gm.fpr,
                        "fpr_phone": gm_phone.fpr,
                        "normal_score_drift_pct": round(drift_pct, 2),
                    }
                )

    roc_png = save_roc_curves_png(roc_curves, assets_dir / "roc_curves.png")
    hist_png = save_score_histogram_png(
        np.asarray(all_normal_scores, dtype=np.float32),
        np.asarray(all_abnormal_scores, dtype=np.float32),
        rep_warn_t,
        rep_crit_t,
        assets_dir / "score_histograms.png",
    )
    cm_png = save_confusion_matrix_png(
        total_tn, total_fp, total_fn, total_tp, assets_dir / "confusion_matrix.png"
    )

    cross_snr_rows: list[dict[str, Any]] = []
    if cfg.evaluation.run_cross_snr:
        manifest_df = load_manifest(cfg.paths.manifest_path)
        cross_snr_rows = run_cross_snr_study(cfg, manifest_df, scope_filter=scope_filter)

    ablation_rows: list[dict[str, Any]] = []
    if cfg.evaluation.run_ablations:
        ablation_rows = run_ablation_suite(cfg, splits_payload, scope_filter=scope_filter)

    aggregates = aggregate_metrics_summary(group_rows)
    payload: dict[str, Any] = {
        "model_type": cfg.model.type,
        "granularity": cfg.training.granularity,
        "per_group_metrics": [r.to_dict() for r in group_rows],
        "aggregates": aggregates,
        "footprints": model_footprints,
        "phone_stress": phone_rows,
        "cross_snr_study": cross_snr_rows,
        "ablations": ablation_rows,
        "worst_failures": worst_failures,
        "plots": {
            "roc_curves": str(roc_png),
            "score_histograms": str(hist_png),
            "confusion_matrix": str(cm_png),
        },
    }

    eval_out_dir.mkdir(parents=True, exist_ok=True)
    out_json = eval_out_dir / "evaluation_results.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("Saved Stage C evaluation results -> %s", out_json)
    return payload
