"""Thin FastAPI-ready inference module loading exported TorchScript/ONNX + model_card.json."""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass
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


def _is_type_level_card(card: dict[str, Any], machine_type: str) -> bool:
    """Return True if a model_card.json represents a per_machine_type bundle."""
    return (
        card.get("machine_type") == machine_type
        and (
            card.get("granularity") == "per_machine_type"
            or card.get("scope") == machine_type
            or card.get("machine_id") == "all"
        )
    )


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
        if machine_id is None and _is_type_level_card(card, machine_type):
            return card_path.parent
        if card.get("scope") == target_scope or (
            machine_id is not None and card_path.parent.name == safe_scope
        ):
            return card_path.parent

    # Fallback ONLY to an explicit per_machine_type bundle;
    # never pick an arbitrary per_machine_id unit.
    for card_path in candidates:
        card = json.loads(card_path.read_text(encoding="utf-8"))
        if model_type and card.get("model_type") != model_type:
            continue
        if _is_type_level_card(card, machine_type):
            return card_path.parent

    raise FileNotFoundError(
        f"No exported model_card.json found under '{exported_root}' for "
        f"machine_type='{machine_type}', machine_id='{machine_id}' "
        f"(and no per_machine_type fallback bundle is present)"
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


@dataclass
class PreloadedBundle:
    """In-memory model bundle avoiding per-request disk deserialization."""

    bundle_dir: Path
    model_card: dict[str, Any]
    feat_cfg: FeaturesConfig
    inf_cfg: InferenceConfig
    scoring_cfg: ScoringConfig
    health_cfg: HealthMappingConfig
    thresholds: CalibratedThresholds
    scaler: FeatureScaler
    ort_session: ort.InferenceSession | None = None
    ts_model: Any | None = None
    emb_ts_model: Any | None = None
    density_class_means: np.ndarray | None = None
    density_precision: np.ndarray | None = None
    gmm_weights: np.ndarray | None = None
    gmm_means: np.ndarray | None = None
    gmm_covariances: np.ndarray | None = None


def load_bundle(
    bundle_dir: Path,
    load_onnx: bool = True,
    load_torchscript: bool = True,
) -> PreloadedBundle:
    """Load model_card.json, scaler, and ONNX/TorchScript runtimes into memory once."""
    model_card = json.loads((bundle_dir / "model_card.json").read_text(encoding="utf-8"))
    feat_cfg = FeaturesConfig.model_validate(model_card["feature_config"])
    inf_cfg = InferenceConfig.model_validate(model_card.get("inference_config", {}))
    scoring_cfg = ScoringConfig.model_validate(model_card["scoring_config"])
    health_cfg = HealthMappingConfig.model_validate(model_card["score_to_health_mapping"])
    thresholds = CalibratedThresholds.from_dict(model_card["threshold"])
    scaler = FeatureScaler.load(bundle_dir / str(model_card["artifacts"]["scaler"]))
    artifacts = model_card["artifacts"]

    ort_session: ort.InferenceSession | None = None
    if load_onnx and artifacts.get("onnx"):
        onnx_file = bundle_dir / str(artifacts["onnx"])
        if onnx_file.exists():
            ort_session = ort.InferenceSession(
                str(onnx_file),
                providers=["CPUExecutionProvider"],
            )

    ts_model: Any | None = None
    if load_torchscript and artifacts.get("torchscript"):
        ts_file = bundle_dir / str(artifacts["torchscript"])
        if ts_file.exists():
            ts_model = torch.jit.load(str(ts_file), map_location="cpu")
            ts_model.eval()

    model_type = str(model_card["model_type"])
    scoring_method = str(
        model_card.get("model_hyperparams", {}).get("scoring_method", "neg_max_softmax")
    )
    emb_ts_model: Any | None = None
    density_class_means: np.ndarray | None = None
    density_precision: np.ndarray | None = None
    gmm_weights: np.ndarray | None = None
    gmm_means: np.ndarray | None = None
    gmm_covariances: np.ndarray | None = None

    if model_type not in ("dense_ae", "conv_ae") and scoring_method in ("mahalanobis", "gmm"):
        emb_ts = bundle_dir / "embeddings.ts.pt"
        if emb_ts.exists():
            emb_ts_model = torch.jit.load(str(emb_ts), map_location="cpu")
            emb_ts_model.eval()
        if scoring_method == "gmm" and (bundle_dir / "cnn_gmm_stats.npz").exists():
            with np.load(bundle_dir / "cnn_gmm_stats.npz") as gmm_d:
                gmm_weights = np.array(gmm_d["weights"])
                gmm_means = np.array(gmm_d["means"])
                gmm_covariances = np.array(gmm_d["covariances"])
        if (bundle_dir / "cnn_density_stats.npz").exists():
            with np.load(bundle_dir / "cnn_density_stats.npz") as d_stats:
                density_class_means = np.array(d_stats["class_means"])
                density_precision = np.array(d_stats["precision"])

    return PreloadedBundle(
        bundle_dir=bundle_dir,
        model_card=model_card,
        feat_cfg=feat_cfg,
        inf_cfg=inf_cfg,
        scoring_cfg=scoring_cfg,
        health_cfg=health_cfg,
        thresholds=thresholds,
        scaler=scaler,
        ort_session=ort_session,
        ts_model=ts_model,
        emb_ts_model=emb_ts_model,
        density_class_means=density_class_means,
        density_precision=density_precision,
        gmm_weights=gmm_weights,
        gmm_means=gmm_means,
        gmm_covariances=gmm_covariances,
    )


def _score_units_with_bundle(
    units: np.ndarray,
    bundle_dir: Path,
    model_card: dict[str, Any],
    use_onnx: bool = False,
    preloaded: PreloadedBundle | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    model_type = str(model_card["model_type"])
    scoring_method = str(
        model_card.get("model_hyperparams", {}).get("scoring_method", "neg_max_softmax")
    )
    if (
        use_onnx
        and model_type not in ("dense_ae", "conv_ae")
        and scoring_method in ("mahalanobis", "gmm")
    ):
        raise ValueError(
            f"scoring_method='{scoring_method}' is unsupported with use_onnx=True; "
            "use TorchScript (use_onnx=False) so embeddings.ts.pt density scoring is used."
        )
    artifacts = model_card["artifacts"]

    if use_onnx and artifacts.get("onnx"):
        sess = (
            preloaded.ort_session
            if preloaded is not None and preloaded.ort_session is not None
            else ort.InferenceSession(
                str(bundle_dir / str(artifacts["onnx"])),
                providers=["CPUExecutionProvider"],
            )
        )
        outputs = sess.run(None, {"input": units.astype(np.float32)})[0]
    else:
        if preloaded is not None and preloaded.ts_model is not None:
            ts_model = preloaded.ts_model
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

    # CNN embedding scoring: Mahalanobis/GMM require TorchScript embeddings & fitted density stats.
    scoring_method = str(
        model_card.get("model_hyperparams", {}).get("scoring_method", "neg_max_softmax")
    )
    if scoring_method in ("mahalanobis", "gmm"):
        if use_onnx:
            raise ValueError(
                f"CNNEmbedding scoring_method='{scoring_method}' is unsupported "
                "with use_onnx=True; refusing silent neg_max_softmax fallback."
            )
        if preloaded is not None and preloaded.emb_ts_model is not None:
            emb_model = preloaded.emb_ts_model
        else:
            emb_ts = bundle_dir / "embeddings.ts.pt"
            if not emb_ts.exists():
                raise FileNotFoundError(
                    f"Missing '{emb_ts}' required for scoring_method='{scoring_method}'; "
                    "refusing silent neg_max_softmax fallback."
                )
            emb_model = torch.jit.load(str(emb_ts), map_location="cpu")
            emb_model.eval()
        with torch.no_grad():
            embs = (
                emb_model(torch.from_numpy(units.astype(np.float32)))
                .cpu()
                .numpy()
                .astype(np.float64)
            )

        if scoring_method == "gmm":
            if (
                preloaded is not None
                and preloaded.gmm_weights is not None
                and preloaded.gmm_means is not None
                and preloaded.gmm_covariances is not None
            ):
                weights = preloaded.gmm_weights
                means = preloaded.gmm_means
                covs = preloaded.gmm_covariances
            else:
                gmm_file = bundle_dir / "cnn_gmm_stats.npz"
                if not gmm_file.exists():
                    raise FileNotFoundError(
                        f"Missing '{gmm_file}' required for scoring_method='gmm'."
                    )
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

        if (
            preloaded is not None
            and preloaded.density_class_means is not None
            and preloaded.density_precision is not None
        ):
            class_means = preloaded.density_class_means
            precision = preloaded.density_precision
        else:
            density_file = bundle_dir / "cnn_density_stats.npz"
            if not density_file.exists():
                raise FileNotFoundError(
                    f"Missing '{density_file}' required for scoring_method='mahalanobis'."
                )
            with np.load(density_file) as d_stats:
                class_means = d_stats["class_means"]
                precision = d_stats["precision"]
        if class_means.size == 0 or precision.size == 0:
            raise ValueError(
                f"Empty Mahalanobis density stats in '{bundle_dir}'; "
                "refusing silent neg_max_softmax fallback."
            )
        dists = [
            np.sum(((embs - mc[None, :]) @ precision) * (embs - mc[None, :]), axis=1)
            for mc in class_means
        ]
        return np.min(np.stack(dists, axis=0), axis=0).astype(np.float32), None

    shifted = outputs - np.max(outputs, axis=-1, keepdims=True)
    probs = np.exp(shifted) / np.sum(np.exp(shifted), axis=-1, keepdims=True)
    scores = (-np.max(probs, axis=-1)).astype(np.float32)
    return scores, None


def predict_with_bundle(
    audio_path_or_array: Path | str | np.ndarray,
    bundle: PreloadedBundle,
    source_sr: int | None = None,
    output_dir: Path = Path("reports/predictions"),
    use_onnx: bool = True,
    generate_plots: bool = True,
    thresholds_override: CalibratedThresholds | None = None,
) -> dict[str, Any]:
    """Run inference using an in-memory PreloadedBundle (shared by API & predict())."""
    t0 = time.perf_counter()
    model_card = bundle.model_card
    feat_cfg = bundle.feat_cfg
    inf_cfg = bundle.inf_cfg
    scoring_cfg = bundle.scoring_cfg
    health_cfg = bundle.health_cfg
    thresholds = thresholds_override or bundle.thresholds

    waveform = load_mono_audio(
        source=audio_path_or_array,
        target_sr=feat_cfg.sample_rate,
        source_sr=source_sr,
        channel=feat_cfg.default_channel,
        min_duration_s=inf_cfg.min_duration_s,
        silence_rms_threshold=inf_cfg.silence_rms_threshold,
    )

    extractor = FeatureExtractor(feat_cfg, scaler=bundle.scaler)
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
        unit_scores, _ = _score_units_with_bundle(
            units,
            bundle.bundle_dir,
            model_card,
            use_onnx=use_onnx,
            preloaded=bundle,
        )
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
            title=f"{model_card['machine_type']} | Status: {status} | Health: {health_score:.1f}",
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
    bundle_dir = resolve_exported_bundle(
        exported_root=exported_dir,
        machine_type=machine_type,
        machine_id=machine_id,
        model_type=model_type,
    )
    bundle = load_bundle(
        bundle_dir,
        load_onnx=use_onnx,
        load_torchscript=not use_onnx,
    )
    return predict_with_bundle(
        audio_path_or_array=audio_path_or_array,
        bundle=bundle,
        source_sr=source_sr,
        output_dir=output_dir,
        use_onnx=use_onnx,
        generate_plots=generate_plots,
    )
