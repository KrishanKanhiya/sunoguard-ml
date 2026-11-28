"""Thin FastAPI-ready inference module loading exported TorchScript/ONNX + model_card.json."""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch

from sunoguard.config import (
    FeaturesConfig,
    HealthMappingConfig,
    InferenceConfig,
    ScoringConfig,
)
from sunoguard.features.extractor import (
    FeatureExtractor,
    FeatureScaler,
    load_mono_audio,
)
from sunoguard.training.scoring import (
    CalibratedThresholds,
    aggregate_unit_scores,
    score_to_health,
)
from sunoguard.viz.plots import save_error_heatmap_png, save_log_mel_png, save_waveform_png


def resolve_exported_bundle(
    exported_root: Path,
    machine_type: str,
    machine_id: str | None = None,
    model_type: str | None = None,
) -> Path:
    """Locate the exported bundle directory containing model_card.json."""
    target_scope = f"{machine_type}/{machine_id}" if machine_id else machine_type
    safe_scope = target_scope.replace("/", "__")

    candidates = sorted(exported_root.rglob("model_card.json"))
    for card_path in candidates:
        card = json.loads(card_path.read_text(encoding="utf-8"))
        if model_type and card.get("model_type") != model_type:
            continue
        if card.get("scope") == target_scope or card_path.parent.name == safe_scope:
            return card_path.parent

    # Fallback to machine_type level bundle when specific machine_id is omitted or not exported.
    for card_path in candidates:
        card = json.loads(card_path.read_text(encoding="utf-8"))
        if model_type and card.get("model_type") != model_type:
            continue
        if card.get("machine_type") == machine_type:
            return card_path.parent

    raise FileNotFoundError(
        f"No exported model_card.json found under '{exported_root}' for "
        f"machine_type='{machine_type}', machine_id='{machine_id}'"
    )


def _chunk_waveform(
    waveform: np.ndarray,
    sample_rate: int,
    chunk_duration_s: float,
    chunk_hop_s: float,
) -> list[np.ndarray]:
    chunk_len = int(round(chunk_duration_s * sample_rate))
    hop_len = max(1, int(round(chunk_hop_s * sample_rate)))
    if waveform.shape[0] <= chunk_len:
        return [waveform]
    chunks: list[np.ndarray] = []
    start = 0
    while start < waveform.shape[0]:
        end = start + chunk_len
        segment = waveform[start:end]
        if segment.shape[0] < chunk_len:
            segment = np.pad(segment, (0, chunk_len - segment.shape[0]), mode="edge")
        chunks.append(segment)
        if end >= waveform.shape[0]:
            break
        start += hop_len
    return chunks


def _score_units_with_bundle(
    units: np.ndarray,
    bundle_dir: Path,
    model_card: dict[str, Any],
    use_onnx: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    model_type = str(model_card["model_type"])
    artifacts = model_card["artifacts"]

    if use_onnx and artifacts.get("onnx"):
        sess = ort.InferenceSession(
            str(bundle_dir / str(artifacts["onnx"])),
            providers=["CPUExecutionProvider"],
        )
        outputs = sess.run(None, {"input": units.astype(np.float32)})[0]
    else:
        ts_file = bundle_dir / str(artifacts["torchscript"])
        ts_model = torch.jit.load(str(ts_file), map_location="cpu")
        ts_model.eval()
        with torch.no_grad():
            outputs = ts_model(torch.from_numpy(units.astype(np.float32))).cpu().numpy()

    if model_type in ("dense_ae", "conv_ae"):
        sq_err = np.square(outputs - units)
        if model_type == "dense_ae":
            unit_scores = np.mean(sq_err, axis=1).astype(np.float32)
            return unit_scores, sq_err.astype(np.float32)
        unit_scores = np.mean(sq_err, axis=(1, 2, 3)).astype(np.float32)
        return unit_scores, sq_err[:, 0, :, :].astype(np.float32)

    # CNN embedding scoring: Mahalanobis / GMM when exported, else neg_max_softmax.
    scoring_method = str(
        model_card.get("model_hyperparams", {}).get("scoring_method", "neg_max_softmax")
    )
    emb_ts = bundle_dir / "embeddings.ts.pt"
    if scoring_method in ("mahalanobis", "gmm") and emb_ts.exists():
        emb_model = torch.jit.load(str(emb_ts), map_location="cpu")
        emb_model.eval()
        with torch.no_grad():
            embs = (
                emb_model(torch.from_numpy(units.astype(np.float32)))
                .cpu()
                .numpy()
                .astype(np.float64)
            )

        gmm_file = bundle_dir / "cnn_gmm_stats.npz"
        if scoring_method == "gmm" and gmm_file.exists():
            with np.load(gmm_file) as gmm_d:
                weights = gmm_d["weights"]
                means = gmm_d["means"]
                covs = gmm_d["covariances"]
            log_probs = []
            for k in range(weights.shape[0]):
                diff = embs - means[k][None, :]
                log_det = -0.5 * float(np.sum(np.log(2.0 * np.pi * covs[k])))
                quad = -0.5 * np.sum(np.square(diff) / covs[k][None, :], axis=1)
                log_probs.append(np.log(weights[k] + 1e-12) + log_det + quad)
            stacked = np.stack(log_probs, axis=1)
            max_lp = np.max(stacked, axis=1, keepdims=True)
            nll = -(max_lp[:, 0] + np.log(np.sum(np.exp(stacked - max_lp), axis=1)))
            return nll.astype(np.float32), None

        density_file = bundle_dir / "cnn_density_stats.npz"
        if density_file.exists():
            with np.load(density_file) as d_stats:
                class_means = d_stats["class_means"]
                precision = d_stats["precision"]
            if class_means.size > 0 and precision.size > 0:
                dists = [
                    np.sum(((embs - mc[None, :]) @ precision) * (embs - mc[None, :]), axis=1)
                    for mc in class_means
                ]
                return np.min(np.stack(dists, axis=0), axis=0).astype(np.float32), None

    shifted = outputs - np.max(outputs, axis=-1, keepdims=True)
    probs = np.exp(shifted) / np.sum(np.exp(shifted), axis=-1, keepdims=True)
    scores = (-np.max(probs, axis=-1)).astype(np.float32)
    return scores, None


def predict(
    audio_path_or_array: Path | str | np.ndarray,
    machine_type: str,
    machine_id: str | None = None,
    model_type: str | None = None,
    source_sr: int | None = None,
    exported_dir: Path = Path("artifacts/exported"),
    output_dir: Path = Path("reports/predictions"),
    use_onnx: bool = False,
    generate_plots: bool = True,
) -> dict[str, Any]:
    """Run end-to-end preprocessing, scoring, health mapping, and PNG plot generation.

    Reuses the exact ``load_mono_audio`` and ``FeatureExtractor`` implementation as training.
    Handles arbitrary sample rates, channel counts, short clips, long chunked clips, and
    raises typed ``AudioValidationError`` subclasses for corrupt/silent/too-short audio.
    """
    t0 = time.perf_counter()
    bundle_dir = resolve_exported_bundle(
        exported_root=exported_dir,
        machine_type=machine_type,
        machine_id=machine_id,
        model_type=model_type,
    )
    model_card = json.loads((bundle_dir / "model_card.json").read_text(encoding="utf-8"))

    feat_cfg = FeaturesConfig.model_validate(model_card["feature_config"])
    inf_cfg = InferenceConfig.model_validate(model_card.get("inference_config", {}))
    scoring_cfg = ScoringConfig.model_validate(model_card["scoring_config"])
    health_cfg = HealthMappingConfig.model_validate(model_card["score_to_health_mapping"])
    thresholds = CalibratedThresholds.from_dict(model_card["threshold"])
    scaler = FeatureScaler.load(bundle_dir / str(model_card["artifacts"]["scaler"]))

    waveform = load_mono_audio(
        source=audio_path_or_array,
        target_sr=feat_cfg.sample_rate,
        source_sr=source_sr,
        channel=feat_cfg.default_channel,
        min_duration_s=inf_cfg.min_duration_s,
        silence_rms_threshold=inf_cfg.silence_rms_threshold,
    )

    extractor = FeatureExtractor(feat_cfg, scaler=scaler)
    chunks = _chunk_waveform(
        waveform,
        sample_rate=feat_cfg.sample_rate,
        chunk_duration_s=inf_cfg.chunk_duration_s,
        chunk_hop_s=inf_cfg.chunk_hop_s,
    )

    chunk_scores: list[float] = []
    all_frame_errors: list[np.ndarray] = []
    first_log_mel: np.ndarray | None = None

    for chunk in chunks:
        mel_norm = extractor.normalize(extractor.extract_log_mel(chunk))
        if first_log_mel is None:
            first_log_mel = mel_norm
        units = extractor.to_model_inputs(mel_norm)
        unit_scores, _ = _score_units_with_bundle(units, bundle_dir, model_card, use_onnx=use_onnx)
        chunk_score = aggregate_unit_scores(
            unit_scores,
            aggregation=scoring_cfg.aggregation,
            top_k_percent=scoring_cfg.top_k_percent,
        )
        chunk_scores.append(chunk_score)
        all_frame_errors.append(unit_scores)

    chunk_arr = np.asarray(chunk_scores, dtype=np.float64)
    if inf_cfg.chunk_aggregation == "max":
        anomaly_score = float(np.max(chunk_arr))
    elif inf_cfg.chunk_aggregation == "mean":
        anomaly_score = float(np.mean(chunk_arr))
    else:
        anomaly_score = aggregate_unit_scores(
            chunk_arr,
            aggregation="top_k",
            top_k_percent=scoring_cfg.top_k_percent,
        )

    health_score, status = score_to_health(anomaly_score, thresholds, health_cfg)
    per_frame_errors = np.concatenate(all_frame_errors, axis=0)

    waveform_path: str | None = None
    spectrogram_path: str | None = None
    heatmap_path: str | None = None

    if generate_plots and first_log_mel is not None:
        req_id = uuid.uuid4().hex[:10]
        req_dir = output_dir / req_id
        wf_file = save_waveform_png(waveform, feat_cfg.sample_rate, req_dir / "waveform.png")
        mel_file = save_log_mel_png(
            first_log_mel, feat_cfg.sample_rate, feat_cfg.hop_length, req_dir / "spectrogram.png"
        )
        hm_file = save_error_heatmap_png(
            first_log_mel,
            all_frame_errors[0],
            feat_cfg.sample_rate,
            feat_cfg.hop_length,
            req_dir / "heatmap.png",
            threshold=thresholds.warning_threshold,
            title=f"{machine_type} | Status: {status} | Health: {health_score:.1f}",
        )
        waveform_path = str(wf_file)
        spectrogram_path = str(mel_file)
        heatmap_path = str(hm_file)

    latency_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "machine_type": model_card["machine_type"],
        "machine_id": model_card["machine_id"],
        "model_version": model_card["model_version"],
        "anomaly_score": round(anomaly_score, 6),
        "health_score": health_score,
        "status": status,
        "warning_threshold": thresholds.warning_threshold,
        "critical_threshold": thresholds.critical_threshold,
        "per_frame_errors": [round(float(x), 6) for x in per_frame_errors.tolist()],
        "waveform_path": waveform_path,
        "spectrogram_path": spectrogram_path,
        "heatmap_path": heatmap_path,
        "duration_s": round(float(waveform.shape[0]) / float(feat_cfg.sample_rate), 3),
        "n_chunks": len(chunks),
        "latency_ms": round(latency_ms, 2),
    }
