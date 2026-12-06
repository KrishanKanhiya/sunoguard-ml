"""Real-smartphone evaluation vs uncalibrated baseline and simulated phone_stress."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from sunoguard.config import CalibrationConfig, PhoneStressConfig
from sunoguard.evaluation.metrics import compute_binary_metrics
from sunoguard.evaluation.phone_stress import apply_phone_degradations
from sunoguard.features.extractor import load_mono_audio
from sunoguard.inference.predictor import load_bundle, predict_with_bundle, resolve_exported_bundle
from sunoguard.training.scoring import CalibratedThresholds
from sunoguard.utils.logging import get_logger

logger = get_logger(__name__)


def _clean_metric_dict(m_dict: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in m_dict.items():
        if isinstance(v, float) and math.isnan(v):
            out[k] = None
        else:
            out[k] = v
    return out


def evaluate_real_phone(
    manifest_path: Path,
    release_dir: Path = Path("artifacts/release/v1.0.0"),
    output_json_path: Path = Path("reports/real_phone_evaluation.json"),
    *,
    use_onnx: bool = True,
) -> dict[str, Any]:
    """Compare clean-threshold, 3-5 min calibrated overlay, and simulated stress performance."""
    if not manifest_path.exists():
        raise FileNotFoundError(f"Phone manifest not found: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    clips: list[dict[str, Any]] = manifest.get("clips", [])
    if not clips:
        raise ValueError(f"Phone manifest '{manifest_path}' contains no valid clips.")

    models_root = release_dir / "models" if (release_dir / "models").exists() else release_dir
    stress_cfg = PhoneStressConfig()
    cal_cfg = CalibrationConfig(method="mean_std", n_std_warning=1.5, n_std_critical=3.0)

    by_unit: dict[str, list[dict[str, Any]]] = {}
    for clip in clips:
        unit_key = f"{clip['machine_type']}/{clip['machine_model_id']}::{clip['unit_name']}"
        by_unit.setdefault(unit_key, []).append(clip)

    unit_results: dict[str, Any] = {}
    for unit_key, unit_clips in sorted(by_unit.items()):
        m_type = unit_clips[0]["machine_type"]
        m_id = unit_clips[0]["machine_model_id"]
        bundle_dir = resolve_exported_bundle(
            exported_root=models_root,
            machine_type=m_type,
            machine_id=m_id,
        )
        bundle = load_bundle(bundle_dir, load_onnx=use_onnx, load_torchscript=not use_onnx)

        cal_clips = [c for c in unit_clips if c["split_role"] == "calibration"]
        eval_clips = [c for c in unit_clips if c["split_role"] == "eval"]

        cal_scores: list[float] = []
        for c in cal_clips:
            pred = predict_with_bundle(
                Path(c["clip_path"]),
                bundle,
                use_onnx=use_onnx,
                generate_plots=False,
            )
            cal_scores.append(float(pred["anomaly_score"]))

        if cal_scores:
            site_thresholds = CalibratedThresholds.fit(
                np.asarray(cal_scores, dtype=np.float64), cal_cfg
            )
        else:
            site_thresholds = bundle.thresholds

        y_true: list[int] = []
        real_scores: list[float] = []
        sim_scores: list[float] = []
        for idx, c in enumerate(eval_clips):
            label_int = 1 if c["label"] == "abnormal" else 0
            y_true.append(label_int)
            pred_real = predict_with_bundle(
                Path(c["clip_path"]),
                bundle,
                use_onnx=use_onnx,
                generate_plots=False,
                thresholds_override=site_thresholds,
            )
            real_scores.append(float(pred_real["anomaly_score"]))

            wave = load_mono_audio(Path(c["clip_path"]), target_sr=bundle.feat_cfg.sample_rate)
            degraded = apply_phone_degradations(
                wave,
                sample_rate=bundle.feat_cfg.sample_rate,
                cfg=stress_cfg,
                seed=42 + idx,
            )
            pred_sim = predict_with_bundle(
                degraded,
                bundle,
                source_sr=bundle.feat_cfg.sample_rate,
                use_onnx=use_onnx,
                generate_plots=False,
            )
            sim_scores.append(float(pred_sim["anomaly_score"]))

        y_arr = np.asarray(y_true, dtype=np.int64)
        real_arr = np.asarray(real_scores, dtype=np.float64)
        sim_arr = np.asarray(sim_scores, dtype=np.float64)

        uncalibrated_m = compute_binary_metrics(
            y_arr,
            real_arr,
            threshold=bundle.thresholds.warning_threshold,
            machine_type=m_type,
            machine_id=m_id,
            snr_db="real_phone_uncalibrated",
        )
        calibrated_m = compute_binary_metrics(
            y_arr,
            real_arr,
            threshold=site_thresholds.warning_threshold,
            machine_type=m_type,
            machine_id=m_id,
            snr_db="real_phone_calibrated",
        )
        sim_m = compute_binary_metrics(
            y_arr,
            sim_arr,
            threshold=bundle.thresholds.warning_threshold,
            machine_type=m_type,
            machine_id=m_id,
            snr_db="simulated_phone_stress",
        )

        # Simulator gap metrics comparing simulated phone stress vs real calibrated phone
        auc_gap = (
            None
            if math.isnan(calibrated_m.roc_auc) or math.isnan(sim_m.roc_auc)
            else round(calibrated_m.roc_auc - sim_m.roc_auc, 4)
        )
        normal_mask = y_arr == 0
        real_norm_med = (
            float(np.median(real_arr[normal_mask])) if np.any(normal_mask) else float("nan")
        )
        sim_norm_med = (
            float(np.median(sim_arr[normal_mask])) if np.any(normal_mask) else float("nan")
        )
        score_ratio = (
            None
            if math.isnan(real_norm_med) or math.isnan(sim_norm_med) or sim_norm_med <= 1e-12
            else round(real_norm_med / sim_norm_med, 4)
        )

        unit_results[unit_key] = {
            "scope": f"{m_type}/{m_id}",
            "unit_name": unit_clips[0]["unit_name"],
            "model_version": bundle.model_card.get("model_version"),
            "calibration_clip_count": len(cal_scores),
            "calibration_total_duration_s": round(
                sum(float(c["duration_s"]) for c in cal_clips), 3
            ),
            "base_thresholds": bundle.thresholds.to_dict(),
            "calibrated_thresholds": site_thresholds.to_dict() if cal_scores else None,
            "uncalibrated_real_phone": _clean_metric_dict(uncalibrated_m.to_dict()),
            "calibrated_real_phone": _clean_metric_dict(calibrated_m.to_dict()),
            "simulated_phone_stress": _clean_metric_dict(sim_m.to_dict()),
            "simulator_gap": {
                "auc_diff_real_minus_sim": auc_gap,
                "fpr_diff_calibrated_minus_uncalibrated": round(
                    calibrated_m.fpr - uncalibrated_m.fpr, 4
                ),
                "normal_median_ratio_real_over_sim": score_ratio,
            },
        }

    report = {
        "generated_at": datetime.now(tz=UTC).isoformat(),
        "manifest_path": str(manifest_path.resolve()),
        "release_dir": str(release_dir.resolve()),
        "units": unit_results,
    }
    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    output_json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md_path = output_json_path.with_suffix(".md")
    md_lines = [
        "# Real-Smartphone Evaluation Report",
        "",
        f"- **Generated:** {report['generated_at']}",
        f"- **Release:** `{release_dir}`",
        "",
        (
            "| Unit | Cal Clips | Cal Dur (s) | Uncal FPR | "
            "Calibrated FPR | Calibrated AUC | Sim AUC | AUC Gap (Real-Sim) |"
        ),
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for uk, res in sorted(unit_results.items()):
        cal_auc = res["calibrated_real_phone"]["roc_auc"]
        sim_auc = res["simulated_phone_stress"]["roc_auc"]
        gap = res["simulator_gap"]["auc_diff_real_minus_sim"]
        md_lines.append(
            f"| `{uk}` | {res['calibration_clip_count']} | "
            f"{res['calibration_total_duration_s']:.1f} | "
            f"{res['uncalibrated_real_phone']['fpr']:.4f} | "
            f"{res['calibrated_real_phone']['fpr']:.4f} | "
            f"{'N/A' if cal_auc is None else f'{cal_auc:.4f}'} | "
            f"{'N/A' if sim_auc is None else f'{sim_auc:.4f}'} | "
            f"{'N/A' if gap is None else f'{gap:+.4f}'} |"
        )
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    logger.info("Saved real-phone evaluation report -> %s & %s", output_json_path, md_path)
    return report
