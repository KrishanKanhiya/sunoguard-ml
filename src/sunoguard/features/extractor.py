"""Single-source-of-truth audio loading, log-mel extraction, scaling, framing, and caching."""

from __future__ import annotations

import functools
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from scipy.signal.windows import hann

from sunoguard.config import FeaturesConfig
from sunoguard.utils.logging import get_logger

logger = get_logger(__name__)
_LIBROSA_MEL_AVAILABLE: bool | None = None


class AudioValidationError(ValueError):
    """Base typed exception for invalid inference or training audio."""


class CorruptAudioError(AudioValidationError):
    """Raised when an audio file or buffer cannot be decoded or contains NaNs."""


class SilentAudioError(AudioValidationError):
    """Raised when audio energy is below the minimum silence threshold."""


class TooShortAudioError(AudioValidationError):
    """Raised when audio duration is shorter than the minimum supported length."""


@dataclass
class FeatureScaler:
    """Global mean/std normalizer fit exclusively on TRAIN split log-mel spectrograms."""

    mean: float
    std: float
    eps: float
    scope: str
    feature_hash: str
    n_clips: int

    def transform(self, log_mel: np.ndarray) -> np.ndarray:
        """Standardize log-mel array using saved train statistics."""
        denom = max(self.std, self.eps)
        return ((log_mel - self.mean) / denom).astype(np.float32)

    def save(self, path: Path) -> Path:
        """Persist scaler parameters to JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> FeatureScaler:
        """Load scaler parameters from JSON."""
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(**data)


@dataclass
class ExtractedClip:
    """Intermediate and final representations extracted from a single audio clip."""

    waveform: np.ndarray
    sample_rate: int
    log_mel_raw: np.ndarray
    log_mel_norm: np.ndarray
    model_inputs: np.ndarray


def load_mono_audio(
    source: Path | str | np.ndarray,
    target_sr: int = 16000,
    source_sr: int | None = None,
    channel: int | None = 0,
    min_duration_s: float | None = None,
    silence_rms_threshold: float | None = None,
) -> np.ndarray:
    """Load audio from path or array, validate, select mono channel, and resample to target_sr."""
    if isinstance(source, (Path, str)):
        path = Path(source)
        if not path.exists():
            raise CorruptAudioError(f"Audio file does not exist: {path}")
        try:
            audio, orig_sr = sf.read(path, dtype="float32", always_2d=True)
        except Exception as exc:
            raise CorruptAudioError(f"Failed to decode audio '{path}': {exc}") from exc
    elif isinstance(source, np.ndarray):
        if source_sr is None or source_sr <= 0:
            raise AudioValidationError("source_sr must be provided (>0) when passing a numpy array")
        orig_sr = int(source_sr)
        arr = np.asarray(source, dtype=np.float32)
        if arr.ndim == 1:
            audio = arr[:, None]
        elif arr.ndim == 2:
            # Handle (samples, channels) vs (channels, samples)
            is_ch_first = arr.shape[0] <= 16 and arr.shape[1] > arr.shape[0]
            audio = arr.T if is_ch_first else arr
        else:
            raise CorruptAudioError(f"Expected 1D or 2D audio array, got shape {arr.shape}")
    else:
        raise TypeError(f"Unsupported audio source type: {type(source).__name__}")

    if audio.size == 0 or audio.shape[0] == 0:
        raise CorruptAudioError("Audio clip has zero samples")
    if not np.all(np.isfinite(audio)):
        raise CorruptAudioError("Audio contains NaN or Inf values")

    n_channels = audio.shape[1]
    if channel is None:
        mono = np.mean(audio, axis=1, dtype=np.float32)
    else:
        if channel >= n_channels:
            logger.debug(
                "Requested channel %d >= available channels %d; falling back to channel 0",
                channel,
                n_channels,
            )
            mono = audio[:, 0].astype(np.float32)
        else:
            mono = audio[:, channel].astype(np.float32)

    duration_s = float(mono.shape[0]) / float(orig_sr)
    if min_duration_s is not None and duration_s < min_duration_s:
        raise TooShortAudioError(
            f"Audio duration {duration_s:.3f}s is below minimum {min_duration_s:.3f}s"
        )

    rms = float(np.sqrt(np.mean(np.square(mono))))
    if silence_rms_threshold is not None and rms < silence_rms_threshold:
        raise SilentAudioError(
            f"Audio RMS {rms:.2e} is below silence threshold {silence_rms_threshold:.2e}"
        )

    if orig_sr != target_sr:
        try:
            mono = librosa.resample(mono, orig_sr=orig_sr, target_sr=target_sr).astype(np.float32)
        except (ImportError, OSError):
            gcd = int(np.gcd(orig_sr, target_sr))
            mono = resample_poly(mono, target_sr // gcd, orig_sr // gcd).astype(np.float32)

    return np.ascontiguousarray(mono, dtype=np.float32)


def _hz_to_mel_slaney(freqs: np.ndarray) -> np.ndarray:
    f_min = 0.0
    f_sp = 200.0 / 3.0
    mels = (freqs - f_min) / f_sp
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = np.log(6.4) / 27.0
    return np.where(
        freqs >= min_log_hz,
        min_log_mel + np.log(np.maximum(freqs, 1e-12) / min_log_hz) / logstep,
        mels,
    )


def _mel_to_hz_slaney(mels: np.ndarray) -> np.ndarray:
    f_min = 0.0
    f_sp = 200.0 / 3.0
    freqs = f_min + f_sp * mels
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = np.log(6.4) / 27.0
    return np.where(
        mels >= min_log_mel,
        min_log_hz * np.exp(logstep * (mels - min_log_mel)),
        freqs,
    )


@functools.lru_cache(maxsize=16)
def _slaney_mel_filterbank(
    sr: int,
    n_fft: int,
    n_mels: int,
    fmin: float,
    fmax: float,
) -> np.ndarray:
    fftfreqs = np.fft.rfftfreq(n=n_fft, d=1.0 / float(sr))
    mels = np.linspace(
        float(_hz_to_mel_slaney(np.array([fmin]))[0]),
        float(_hz_to_mel_slaney(np.array([fmax]))[0]),
        n_mels + 2,
    )
    mel_f = _mel_to_hz_slaney(mels)
    fdiff = np.diff(mel_f)
    ramps = np.subtract.outer(mel_f, fftfreqs)
    lower = -ramps[:n_mels] / np.maximum(fdiff[:n_mels, None], 1e-12)
    upper = ramps[2 : n_mels + 2] / np.maximum(fdiff[1 : n_mels + 1, None], 1e-12)
    weights = np.maximum(0.0, np.minimum(lower, upper))
    enorm = 2.0 / np.maximum(mel_f[2 : n_mels + 2] - mel_f[:n_mels], 1e-12)
    weights *= enorm[:, None]
    return np.asarray(weights, dtype=np.float32)


def _scipy_melspectrogram(waveform: np.ndarray, cfg: FeaturesConfig) -> np.ndarray:
    """Exact Slaney-normalized mel spectrogram via NumPy/SciPy (no numba JIT dependency)."""
    y = np.pad(waveform.astype(np.float32), (cfg.n_fft // 2, cfg.n_fft // 2), mode="constant")
    win = hann(cfg.win_length, sym=False).astype(np.float32)
    if cfg.win_length < cfg.n_fft:
        pad_left = (cfg.n_fft - cfg.win_length) // 2
        pad_right = cfg.n_fft - cfg.win_length - pad_left
        win = np.pad(win, (pad_left, pad_right), mode="constant")
    frames = np.lib.stride_tricks.sliding_window_view(y, cfg.n_fft)[:: cfg.hop_length]
    spec = np.abs(np.fft.rfft(frames * win[None, :], axis=1)).T
    power_spec = np.power(spec, cfg.power, dtype=np.float32)
    mel_basis = _slaney_mel_filterbank(
        cfg.sample_rate, cfg.n_fft, cfg.n_mels, cfg.fmin, cfg.fmax
    )
    return np.asarray(mel_basis @ power_spec, dtype=np.float32)


def compute_log_mel(waveform: np.ndarray, cfg: FeaturesConfig) -> np.ndarray:
    """Compute log10 mel spectrogram of shape (n_mels, n_frames)."""
    global _LIBROSA_MEL_AVAILABLE
    if _LIBROSA_MEL_AVAILABLE is not False:
        try:
            mel_spec = librosa.feature.melspectrogram(
                y=waveform,
                sr=cfg.sample_rate,
                n_fft=cfg.n_fft,
                hop_length=cfg.hop_length,
                win_length=cfg.win_length,
                n_mels=cfg.n_mels,
                fmin=cfg.fmin,
                fmax=cfg.fmax,
                power=cfg.power,
            )
            _LIBROSA_MEL_AVAILABLE = True
        except (ImportError, OSError) as exc:
            _LIBROSA_MEL_AVAILABLE = False
            logger.warning(
                "librosa.feature.melspectrogram unavailable (%s); using NumPy/SciPy Slaney mel.",
                exc,
            )
            mel_spec = _scipy_melspectrogram(waveform, cfg)
    else:
        mel_spec = _scipy_melspectrogram(waveform, cfg)

    log_mel = np.asarray(np.log10(np.maximum(mel_spec, cfg.log_eps)), dtype=np.float32)
    if cfg.clip_norm_mode == "clip_dc":
        log_mel = (log_mel - float(np.mean(log_mel))).astype(np.float32)
    elif cfg.clip_norm_mode == "cmn_band":
        log_mel = (log_mel - np.mean(log_mel, axis=1, keepdims=True)).astype(np.float32)
    return log_mel


def stack_frames(log_mel: np.ndarray, frame_stack: int, frame_stride: int = 1) -> np.ndarray:
    """Stack consecutive mel frames into (n_vectors, frame_stack * n_mels) vectors."""
    n_mels, n_frames = log_mel.shape
    if n_frames < frame_stack:
        pad_width = frame_stack - n_frames
        log_mel = np.pad(log_mel, ((0, 0), (0, pad_width)), mode="edge")
        n_frames = frame_stack

    # Transpose to (n_frames, n_mels) so each stacked row concatenates P consecutive frames.
    frames_t = log_mel.T
    indices = range(0, n_frames - frame_stack + 1, frame_stride)
    stacked = np.stack([frames_t[i : i + frame_stack].reshape(-1) for i in indices], axis=0)
    return np.ascontiguousarray(stacked, dtype=np.float32)


def extract_patches(
    log_mel: np.ndarray,
    patch_frames: int,
    patch_hop_frames: int,
) -> np.ndarray:
    """Slice log-mel spectrogram into (n_patches, 1, n_mels, patch_frames) patches."""
    n_mels, n_frames = log_mel.shape
    if n_frames < patch_frames:
        pad_width = patch_frames - n_frames
        log_mel = np.pad(log_mel, ((0, 0), (0, pad_width)), mode="edge")
        n_frames = patch_frames

    starts = list(range(0, n_frames - patch_frames + 1, patch_hop_frames))
    if starts[-1] + patch_frames < n_frames:
        starts.append(n_frames - patch_frames)

    patches = np.stack([log_mel[:, s : s + patch_frames] for s in starts], axis=0)
    return np.ascontiguousarray(patches[:, None, :, :], dtype=np.float32)


class FeatureExtractor:
    """Shared feature extractor used identically across training, evaluation, and inference."""

    def __init__(self, cfg: FeaturesConfig, scaler: FeatureScaler | None = None) -> None:
        self.cfg = cfg
        self.scaler = scaler

    def extract_log_mel(self, waveform: np.ndarray) -> np.ndarray:
        """Compute raw log-mel spectrogram from mono waveform."""
        return compute_log_mel(waveform, self.cfg)

    def normalize(self, log_mel: np.ndarray) -> np.ndarray:
        """Apply train-fitted global normalization if scaler is attached."""
        if self.scaler is None:
            return log_mel.astype(np.float32)
        return self.scaler.transform(log_mel)

    def to_model_inputs(self, log_mel: np.ndarray) -> np.ndarray:
        """Convert normalized (n_mels, n_frames) spectrogram into frames or patches."""
        if self.cfg.representation == "frames":
            return stack_frames(
                log_mel,
                frame_stack=self.cfg.frame_stack,
                frame_stride=self.cfg.frame_stride,
            )
        return extract_patches(
            log_mel,
            patch_frames=self.cfg.patch_frames,
            patch_hop_frames=self.cfg.patch_hop_frames,
        )

    def extract_from_audio(
        self,
        source: Path | str | np.ndarray,
        source_sr: int | None = None,
        channel: int | None = None,
        min_duration_s: float | None = None,
        silence_rms_threshold: float | None = None,
    ) -> ExtractedClip:
        """Full deterministic preprocessing pipeline from audio to model inputs."""
        selected_channel = self.cfg.default_channel if channel is None else channel
        waveform = load_mono_audio(
            source=source,
            target_sr=self.cfg.sample_rate,
            source_sr=source_sr,
            channel=selected_channel,
            min_duration_s=min_duration_s,
            silence_rms_threshold=silence_rms_threshold,
        )
        log_mel_raw = self.extract_log_mel(waveform)
        log_mel_norm = self.normalize(log_mel_raw)
        model_inputs = self.to_model_inputs(log_mel_norm)
        return ExtractedClip(
            waveform=waveform,
            sample_rate=self.cfg.sample_rate,
            log_mel_raw=log_mel_raw,
            log_mel_norm=log_mel_norm,
            model_inputs=model_inputs,
        )


def fit_scaler_from_train_records(
    train_records: list[dict[str, Any]],
    data_root: Path,
    cfg: FeaturesConfig,
    scope: str,
) -> FeatureScaler:
    """Compute exact global mean/std across TRAIN normal clips only (streaming O(1) memory)."""
    if not train_records:
        raise ValueError(f"Cannot fit FeatureScaler for '{scope}': train split is empty")

    for rec in train_records:
        if int(rec.get("label", 0)) != 0:
            raise ValueError(f"Refusing to fit FeatureScaler on non-normal clip: {rec.get('path')}")

    total_count = 0
    total_sum = 0.0
    total_sq_sum = 0.0

    for rec in train_records:
        wav_path = data_root / str(rec["path"])
        waveform = load_mono_audio(
            wav_path,
            target_sr=cfg.sample_rate,
            channel=cfg.default_channel,
        )
        log_mel = compute_log_mel(waveform, cfg).astype(np.float64)
        total_count += log_mel.size
        total_sum += float(np.sum(log_mel))
        total_sq_sum += float(np.sum(np.square(log_mel)))

    mean = total_sum / float(total_count)
    variance = max(0.0, (total_sq_sum / float(total_count)) - (mean * mean))
    std = float(np.sqrt(variance))

    return FeatureScaler(
        mean=float(mean),
        std=std,
        eps=cfg.scaler_eps,
        scope=scope,
        feature_hash=cfg.feature_hash(),
        n_clips=len(train_records),
    )


def compute_cache_key(
    cfg: FeaturesConfig,
    scope: str,
    split_name: str,
    manifest_hash: str,
) -> str:
    """Compute a unique config- and manifest-hashed cache key."""
    safe_scope = scope.replace("/", "__")
    raw = f"{cfg.feature_hash()}:{manifest_hash}:{safe_scope}:{split_name}".encode()
    digest = hashlib.sha256(raw).hexdigest()[:12]
    return f"{safe_scope}__{split_name}__{cfg.representation}__{cfg.feature_hash()}_{digest}"


def build_and_cache_features(
    splits_payload: dict[str, Any],
    data_root: Path,
    cache_dir: Path,
    artifacts_dir: Path,
    cfg: FeaturesConfig,
    granularity: str = "per_machine_id",
    force: bool = False,
) -> dict[str, dict[str, Path]]:
    """Fit train-only scalers and cache normalized log-mel shards (.npz) with config hashes."""
    if granularity not in ("per_machine_id", "per_machine_type"):
        raise ValueError(f"Unsupported granularity: {granularity}")

    scopes: dict[str, dict[str, list[dict[str, Any]]]] = splits_payload[granularity]
    manifest_hash = str(splits_payload.get("manifest_hash", "unknown"))

    cache_dir.mkdir(parents=True, exist_ok=True)
    scalers_dir = artifacts_dir / "scalers" / granularity
    scalers_dir.mkdir(parents=True, exist_ok=True)

    index: dict[str, dict[str, Path]] = {}

    for scope, split_dict in scopes.items():
        safe_scope = scope.replace("/", "__")
        scaler_path = scalers_dir / f"{safe_scope}__{cfg.feature_hash()}.json"

        if scaler_path.exists() and not force:
            scaler = FeatureScaler.load(scaler_path)
            logger.info("Loaded cached train scaler for %s -> %s", scope, scaler_path.name)
        else:
            scaler = fit_scaler_from_train_records(split_dict["train"], data_root, cfg, scope)
            scaler.save(scaler_path)
            logger.info(
                "Fit train-only scaler for %s (n=%d, mean=%.4f, std=%.4f)",
                scope,
                scaler.n_clips,
                scaler.mean,
                scaler.std,
            )

        extractor = FeatureExtractor(cfg, scaler=scaler)
        scope_paths: dict[str, Path] = {"scaler": scaler_path}

        for split_name in ("train", "val", "test"):
            records = split_dict[split_name]
            cache_key = compute_cache_key(cfg, scope, split_name, manifest_hash)
            shard_path = cache_dir / f"{cache_key}.npz"

            if shard_path.exists() and not force:
                scope_paths[split_name] = shard_path
                continue

            clip_mels: list[np.ndarray] = []
            labels: list[int] = []
            snrs: list[int] = []
            machine_ids: list[str] = []
            paths: list[str] = []

            for rec in records:
                rel_path = str(rec["path"])
                wav_path = data_root / rel_path
                if split_name == "train" and cfg.channel_mode == "multi_channel_aug":
                    info = sf.info(wav_path)
                    channels_to_use = list(range(info.channels))
                else:
                    channels_to_use = [cfg.default_channel]

                for ch in channels_to_use:
                    extracted = extractor.extract_from_audio(wav_path, channel=ch)
                    clip_mels.append(extracted.log_mel_norm.astype(np.float32))
                    labels.append(int(rec["label"]))
                    snrs.append(int(rec["snr_db"]))
                    machine_ids.append(str(rec["machine_id"]))
                    paths.append(rel_path)

            # Pad ragged frame counts if any clip differs slightly, storing exact lengths.
            max_frames = max((m.shape[1] for m in clip_mels), default=0)
            mel_batch = np.zeros((len(clip_mels), cfg.n_mels, max_frames), dtype=np.float32)
            mel_lengths = np.zeros(len(clip_mels), dtype=np.int32)
            for idx, mel in enumerate(clip_mels):
                mel_lengths[idx] = mel.shape[1]
                mel_batch[idx, :, : mel.shape[1]] = mel

            np.savez(
                shard_path,
                log_mels=mel_batch,
                mel_lengths=mel_lengths,
                labels=np.asarray(labels, dtype=np.int64),
                snrs=np.asarray(snrs, dtype=np.int64),
                machine_ids=np.asarray(machine_ids),
                paths=np.asarray(paths),
                scope=np.asarray([scope]),
                split=np.asarray([split_name]),
                feature_hash=np.asarray([cfg.feature_hash()]),
                manifest_hash=np.asarray([manifest_hash]),
            )
            scope_paths[split_name] = shard_path
            logger.info(
                "Cached %s/%s (%d entries) -> %s",
                scope,
                split_name,
                len(clip_mels),
                shard_path.name,
            )

        index[scope] = scope_paths

    return index
