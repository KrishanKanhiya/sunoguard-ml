"""Compare top_k(10%) vs mean frame aggregation across all 8 scopes and seeds 42-44."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from sunoguard.config import CalibrationConfig, PhoneStressConfig, ScoringConfig, load_config
from sunoguard.data.dataset import MIMIIDataset
from sunoguard.data.splits import load_splits
from sunoguard.evaluation.metrics import compute_binary_metrics
from sunoguard.evaluation.phone_stress import apply_phone_degradations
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
    score_clip_dataset,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def eval_ckpt(
    ckpt_path: Path,
    scope: str,
    cfg: Any,
    feature_index: dict[str, dict[str, Path]],
    device: torch.device,
    sc_cfg: ScoringConfig,
    seed_label: int,
    run_phone: bool = False,
) -> dict[str, Any]:
    model, ckpt = load_model_checkpoint(ckpt_path, map_location=device)
    scaler = FeatureScaler.load(Path(str(ckpt["scaler_path"])))
    val_ds = MIMIIDataset(feature_index[scope]["val"], cfg, scaler, is_train=False, clip_level=True)
    test_ds = MIMIIDataset(
        feature_index[scope]["test"], cfg, scaler, is_train=False, clip_level=True
    )

    cal_cfg = CalibrationConfig(method="mean_std", n_std_warning=1.5, n_std_critical=3.0)
    val_scores, _, _ = score_clip_dataset(model, val_ds, sc_cfg, device)
    thr = CalibratedThresholds.fit(val_scores, cal_cfg)

    test_scores, _, metas = score_clip_dataset(model, test_ds, sc_cfg, device)
    labels = np.array([int(m["label"]) for m in metas], dtype=np.int64)
    m_type, m_id = scope.split("/")
    gm = compute_binary_metrics(
        labels,
        test_scores,
        threshold=thr.warning_threshold,
        machine_type=m_type,
        machine_id=m_id,
        snr_db=6,
    )

    phone_auc: float | None = None
    if run_phone:
        ext = FeatureExtractor(cfg.features, scaler=scaler)
        p_cfg = PhoneStressConfig()
        p_scores: list[float] = []
        with torch.no_grad():
            model.eval()
            for idx, m in enumerate(metas):
                wav_path = cfg.paths.data_root / str(m["path"])
                w = load_mono_audio(wav_path, target_sr=cfg.features.sample_rate)
                deg = apply_phone_degradations(
                    w, cfg.features.sample_rate, p_cfg, seed=seed_label + idx
                )
                mel_norm = ext.extract_from_audio(
                    deg, source_sr=cfg.features.sample_rate
                ).log_mel_norm
                units = torch.from_numpy(ext.to_model_inputs(mel_norm)).to(device)
                us, _ = model.score_units(units)
                p_scores.append(aggregate_unit_scores(us, sc_cfg.aggregation, sc_cfg.top_k_percent))
        pm = compute_binary_metrics(
            labels, np.asarray(p_scores, dtype=np.float64), threshold=thr.warning_threshold,
            machine_type=m_type, machine_id=m_id, snr_db="phone_stress"
        )
        phone_auc = round(pm.roc_auc, 4)

    return {
        "scope": scope,
        "seed": seed_label,
        "agg": sc_cfg.aggregation,
        "val_cv": round(float(np.std(val_scores) / max(float(np.mean(val_scores)), 1e-12)), 4),
        "clean_auc": round(gm.roc_auc, 4),
        "clean_pauc": round(gm.partial_auc, 4),
        "clean_f1": round(gm.f1, 4),
        "clean_recall": round(gm.recall, 4),
        "clean_fpr": round(gm.fpr, 4),
        "phone_auc": phone_auc,
    }


def main() -> None:
    cfg = load_config(REPO_ROOT / "configs" / "fan_slider_6db_p3.yaml", seed=42)
    splits_payload = load_splits(cfg.paths.splits_dir)
    feature_index = build_and_cache_features(
        splits_payload=splits_payload,
        data_root=cfg.paths.data_root,
        cache_dir=cfg.paths.cache_dir,
        artifacts_dir=cfg.paths.artifacts_dir,
        cfg=cfg.features,
        granularity="per_machine_id",
        force=False,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_scopes = sorted(feature_index.keys())
    aggs = [
        ScoringConfig(aggregation="top_k", top_k_percent=10.0),
        ScoringConfig(aggregation="mean", top_k_percent=10.0),
    ]

    all_rows: list[dict[str, Any]] = []
    # 1. All 8 scopes at seed 42
    for scope in all_scopes:
        ckpt_p = (
            cfg.paths.artifacts_dir
            / "runs"
            / "per_machine_id"
            / "dense_ae"
            / scope.replace("/", "__")
            / "best.pt"
        )
        for sc_cfg in aggs:
            all_rows.append(
                eval_ckpt(ckpt_p, scope, cfg, feature_index, device, sc_cfg, 42, run_phone=False)
            )

    # 2. Multi-seed 43, 44 on stored p3 checkpoints + phone stress
    ms_rows: list[dict[str, Any]] = []
    for seed_val, dir_name in [(42, None), (43, "p3_seed43"), (44, "p3_seed44")]:
        for scope in ("fan/id_00", "fan/id_04", "slider/id_00", "slider/id_06"):
            safe = scope.replace("/", "__")
            if dir_name is None:
                ckpt_p = (
                    cfg.paths.artifacts_dir
                    / "runs"
                    / "per_machine_id"
                    / "dense_ae"
                    / safe
                    / "best.pt"
                )
            else:
                ckpt_p = (
                    REPO_ROOT
                    / "artifacts"
                    / "studies"
                    / "multiseed"
                    / dir_name
                    / "runs"
                    / "per_machine_id"
                    / "dense_ae"
                    / safe
                    / "best.pt"
                )
            if ckpt_p.exists():
                for sc_cfg in aggs:
                    ms_rows.append(
                        eval_ckpt(
                            ckpt_p,
                            scope,
                            cfg,
                            feature_index,
                            device,
                            sc_cfg,
                            seed_val,
                            run_phone=True,
                        )
                    )

    payload = {"seed42_all_8_scopes": all_rows, "multiseed_42_44_with_phone": ms_rows}
    out = REPO_ROOT / "reports" / "phase6_mean_vs_topk_all8.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
