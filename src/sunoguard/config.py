"""Typed Pydantic configuration schema and YAML loader for SunoGuard ML."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, model_validator


class ProjectConfig(BaseModel):
    name: str = "sunoguard-ml"
    seed: int = 42
    deterministic: bool = True
    device: Literal["auto", "cuda", "cpu"] = "auto"
    num_workers: int = Field(default=0, ge=0)


class PathsConfig(BaseModel):
    data_root: Path = Path("data/raw")
    manifest_path: Path = Path("data/manifests/manifest.parquet")
    splits_dir: Path = Path("data/splits")
    cache_dir: Path = Path("data/cache")
    artifacts_dir: Path = Path("artifacts")
    reports_dir: Path = Path("reports")
    mlflow_tracking_uri: str = "sqlite:///artifacts/mlruns.db"


class DownloadConfig(BaseModel):
    zenodo_record_id: str = "3384388"
    machine_types: list[str] = Field(default_factory=lambda: ["valve", "pump", "fan", "slider"])
    snr_dbs: list[int] = Field(default_factory=lambda: [-6, 0, 6])
    verify_checksum: bool = True
    resume: bool = True
    extract: bool = True
    timeout_s: int = Field(default=60, gt=0)


class SplitConfig(BaseModel):
    train_ratio: float = Field(default=0.80, gt=0.0, lt=1.0)
    val_ratio: float = Field(default=0.10, gt=0.0, lt=1.0)
    test_ratio: float = Field(default=0.10, gt=0.0, lt=1.0)
    balance_test_normal: bool = False
    granularity: Literal["per_machine_id", "per_machine_type"] = "per_machine_id"

    @model_validator(mode="after")
    def _check_ratios_sum_to_one(self) -> SplitConfig:
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Split ratios must sum to 1.0, got {total:.6f}")
        return self


class DataConfig(BaseModel):
    expected_sample_rate: int = Field(default=16000, gt=0)
    expected_duration_s: float = Field(default=10.0, gt=0.0)
    duration_tolerance_s: float = Field(default=0.25, ge=0.0)
    expected_channels: int = Field(default=8, ge=1)
    min_rms_threshold: float = Field(default=1.0e-7, ge=0.0)
    split: SplitConfig = Field(default_factory=SplitConfig)


class FeaturesConfig(BaseModel):
    sample_rate: int = Field(default=16000, gt=0)
    channel_mode: Literal["single", "multi_channel_aug"] = "single"
    default_channel: int = Field(default=0, ge=0)
    n_fft: int = Field(default=1024, gt=0)
    hop_length: int = Field(default=512, gt=0)
    win_length: int = Field(default=1024, gt=0)
    n_mels: int = Field(default=128, gt=0)
    fmin: float = Field(default=20.0, ge=0.0)
    fmax: float = Field(default=8000.0, gt=0.0)
    power: float = Field(default=2.0, gt=0.0)
    log_eps: float = Field(default=1.0e-6, gt=0.0)
    representation: Literal["frames", "patches"] = "frames"
    frame_stack: int = Field(default=5, ge=1)
    frame_stride: int = Field(default=1, ge=1)
    patch_frames: int = Field(default=64, ge=1)
    patch_hop_frames: int = Field(default=32, ge=1)
    scaler_eps: float = Field(default=1.0e-6, gt=0.0)
    clip_norm_mode: Literal["none", "clip_dc", "cmn_band"] = "none"

    def feature_hash(self) -> str:
        """Deterministic short SHA-256 hash of feature extraction parameters."""
        payload = self.model_dump(mode="json")
        if payload.get("clip_norm_mode", "none") == "none":
            payload.pop("clip_norm_mode", None)
        raw = json.dumps(payload, sort_keys=True).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:12]


class AugmentationConfig(BaseModel):
    enabled: bool = True
    gaussian_noise_prob: float = Field(default=0.5, ge=0.0, le=1.0)
    gaussian_noise_snr_db: tuple[float, float] = (10.0, 30.0)
    random_gain_prob: float = Field(default=0.5, ge=0.0, le=1.0)
    random_gain_db: tuple[float, float] = (-6.0, 6.0)
    time_shift_prob: float = Field(default=0.3, ge=0.0, le=1.0)
    time_shift_max_frac: float = Field(default=0.1, ge=0.0, le=0.5)
    spec_augment_prob: float = Field(default=0.5, ge=0.0, le=1.0)
    freq_mask_max_width: int = Field(default=16, ge=0)
    time_mask_max_width: int = Field(default=16, ge=0)
    mic_lowpass_prob: float = Field(default=0.25, ge=0.0, le=1.0)
    mic_lowpass_cutoff_hz: tuple[float, float] = (3400.0, 7000.0)
    mic_highpass_prob: float = Field(default=0.0, ge=0.0, le=1.0)
    mic_highpass_cutoff_hz: tuple[float, float] = (120.0, 260.0)


class DenseAEConfig(BaseModel):
    input_dim: int = Field(default=640, gt=0)
    hidden_dims: list[int] = Field(default_factory=lambda: [128, 128, 128, 128])
    bottleneck_dim: int = Field(default=8, gt=0)
    dropout: float = Field(default=0.0, ge=0.0, lt=1.0)


class ConvAEConfig(BaseModel):
    in_channels: int = Field(default=1, ge=1)
    channels: list[int] = Field(default_factory=lambda: [32, 64, 128])
    bottleneck_dim: int = Field(default=64, gt=0)


class CNNEmbeddingConfig(BaseModel):
    channels: list[int] = Field(default_factory=lambda: [32, 64, 128, 256])
    embedding_dim: int = Field(default=128, gt=0)
    proxy_target: Literal["machine_id", "snr", "machine_id_snr"] = "machine_id_snr"
    scoring_method: Literal["neg_max_softmax", "mahalanobis", "gmm"] = "mahalanobis"
    gmm_components: int = Field(default=4, ge=1)


class EnsembleConfig(BaseModel):
    ae_weight: float = Field(default=0.5, ge=0.0)
    cnn_weight: float = Field(default=0.5, ge=0.0)


class ModelConfig(BaseModel):
    type: Literal["dense_ae", "conv_ae", "cnn_embedding", "ensemble"] = "dense_ae"
    dense_ae: DenseAEConfig = Field(default_factory=DenseAEConfig)
    conv_ae: ConvAEConfig = Field(default_factory=ConvAEConfig)
    cnn_embedding: CNNEmbeddingConfig = Field(default_factory=CNNEmbeddingConfig)
    ensemble: EnsembleConfig = Field(default_factory=EnsembleConfig)


class TrainingConfig(BaseModel):
    granularity: Literal["per_machine_id", "per_machine_type"] = "per_machine_id"
    batch_size: int = Field(default=128, gt=0)
    epochs: int = Field(default=100, gt=0)
    lr: float = Field(default=1.0e-3, gt=0.0)
    weight_decay: float = Field(default=1.0e-4, ge=0.0)
    scheduler: Literal["cosine", "plateau", "none"] = "cosine"
    grad_clip_norm: float = Field(default=1.0, gt=0.0)
    early_stopping_patience: int = Field(default=10, ge=1)
    early_stopping_min_delta: float = Field(default=1.0e-5, ge=0.0)
    use_amp: bool = True


class CalibrationConfig(BaseModel):
    method: Literal["percentile", "mean_std"] = "percentile"
    percentile_warning: float = Field(default=95.0, gt=0.0, lt=100.0)
    percentile_critical: float = Field(default=99.0, gt=0.0, lt=100.0)
    n_std_warning: float = Field(default=2.0, gt=0.0)
    n_std_critical: float = Field(default=3.5, gt=0.0)


class HealthMappingConfig(BaseModel):
    scale_alpha: float = Field(default=1.5, gt=0.0)
    healthy_min: float = Field(default=70.0, gt=0.0, lt=100.0)
    warning_min: float = Field(default=40.0, ge=0.0, lt=100.0)


class ScoringConfig(BaseModel):
    aggregation: Literal["top_k", "mean"] = "top_k"
    top_k_percent: float = Field(default=10.0, gt=0.0, le=100.0)
    calibration: CalibrationConfig = Field(default_factory=CalibrationConfig)
    health_mapping: HealthMappingConfig = Field(default_factory=HealthMappingConfig)


class PhoneStressConfig(BaseModel):
    bandpass_hz: tuple[float, float] = (300.0, 3400.0)
    agc_target_rms: float = Field(default=0.1, gt=0.0)
    ambient_noise_snr_db: float = 15.0
    clip_threshold: float = Field(default=0.8, gt=0.0, le=1.0)


class EvaluationConfig(BaseModel):
    pauc_max_fpr: float = Field(default=0.1, gt=0.0, lt=1.0)
    run_cross_snr: bool = True
    run_ablations: bool = False
    run_phone_stress_test: bool = True
    phone_stress: PhoneStressConfig = Field(default_factory=PhoneStressConfig)


class ExportConfig(BaseModel):
    torchscript: bool = True
    onnx: bool = True
    onnx_opset: int = Field(default=17, ge=11)


class InferenceConfig(BaseModel):
    min_duration_s: float = Field(default=0.5, gt=0.0)
    silence_rms_threshold: float = Field(default=1.0e-4, ge=0.0)
    chunk_duration_s: float = Field(default=10.0, gt=0.0)
    chunk_hop_s: float = Field(default=5.0, gt=0.0)
    chunk_aggregation: Literal["max", "top_k_mean", "mean"] = "max"


class AppConfig(BaseModel):
    project: ProjectConfig = Field(default_factory=ProjectConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    download: DownloadConfig = Field(default_factory=DownloadConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    features: FeaturesConfig = Field(default_factory=FeaturesConfig)
    augmentation: AugmentationConfig = Field(default_factory=AugmentationConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    scoring: ScoringConfig = Field(default_factory=ScoringConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    export: ExportConfig = Field(default_factory=ExportConfig)
    inference: InferenceConfig = Field(default_factory=InferenceConfig)

    def config_hash(self) -> str:
        """Return a deterministic SHA-256 digest of the entire validated config."""
        payload = self.model_dump(mode="json")
        feat = payload.get("features", {})
        if feat.get("clip_norm_mode", "none") == "none":
            feat.pop("clip_norm_mode", None)
        aug = payload.get("augmentation", {})
        if aug.get("mic_highpass_prob", 0.0) == 0.0:
            aug.pop("mic_highpass_prob", None)
            aug.pop("mic_highpass_cutoff_hz", None)
        raw = json.dumps(payload, sort_keys=True).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:16]


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _apply_dot_overrides(data: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    result = dict(data)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Invalid override '{item}'. Expected key.path=value")
        key_path, raw_val = item.split("=", 1)
        parsed_val = yaml.safe_load(raw_val)
        parts = key_path.split(".")
        cursor = result
        for part in parts[:-1]:
            if part not in cursor or not isinstance(cursor[part], dict):
                cursor[part] = {}
            cursor = cursor[part]
        cursor[parts[-1]] = parsed_val
    return result


def _load_yaml_with_base(path: Path, seen: set[Path] | None = None) -> dict[str, Any]:
    resolved = path.resolve()
    visited = seen or set()
    if resolved in visited:
        raise ValueError(f"Circular base_config reference detected: {resolved}")
    visited.add(resolved)

    if not resolved.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    loaded = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(loaded).__name__}")

    raw = dict(loaded)
    base_ref = raw.pop("base_config", None)
    if base_ref is not None:
        base_path = Path(str(base_ref))
        if not base_path.is_absolute():
            base_path = resolved.parent / base_path
        base_dict = _load_yaml_with_base(base_path, visited)
        raw = _deep_merge(base_dict, raw)
    return raw


def load_config(
    config_path: Path | str | None = None,
    seed: int | None = None,
    overrides: list[str] | None = None,
) -> AppConfig:
    """Load YAML config file, merge optional base_config, apply CLI overrides, and validate."""
    raw: dict[str, Any] = {}
    if config_path is not None:
        raw = _load_yaml_with_base(Path(config_path))

    if overrides:
        raw = _apply_dot_overrides(raw, overrides)

    cfg = AppConfig.model_validate(raw)
    if seed is not None:
        cfg.project.seed = seed
    return cfg
