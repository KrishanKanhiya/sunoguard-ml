"""MIMII dataset scanner, audio integrity validator, and manifest writer."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import soundfile as sf

from sunoguard.config import DataConfig
from sunoguard.utils.logging import get_logger
from sunoguard.utils.repro import sha256_file

logger = get_logger(__name__)

# Supports standard MIMII layout: {snr}_dB_{machine}/{machine}/id_XX/{normal|abnormal}/NNNN.wav
# Also handles layouts where the extra {machine}/ nesting is omitted.
SNR_DIR_RE = re.compile(r"^(?P<snr>-?\d+)_dB_(?P<machine>[a-zA-Z0-9_]+)$", re.IGNORECASE)
ID_DIR_RE = re.compile(r"^id_(?P<id>\d+)$", re.IGNORECASE)

MANIFEST_COLUMNS = [
    "path",
    "snr_db",
    "machine_type",
    "machine_id",
    "label",
    "n_channels",
    "duration_s",
    "sample_rate",
    "file_hash",
    "is_valid",
    "issue",
]


@dataclass
class ManifestRecord:
    """Single audio file entry in the dataset manifest."""

    path: str
    snr_db: int
    machine_type: str
    machine_id: str
    label: int
    n_channels: int
    duration_s: float
    sample_rate: int
    file_hash: str
    is_valid: bool
    issue: str


def parse_mimii_path(wav_path: Path, data_root: Path) -> tuple[int, str, str, int] | None:
    """Extract (snr_db, machine_type, machine_id, label) from MIMII relative path."""
    rel = wav_path.relative_to(data_root)
    parts = rel.parts
    if len(parts) < 4:
        return None

    snr_match = SNR_DIR_RE.match(parts[0])
    if not snr_match:
        return None

    snr_db = int(snr_match.group("snr"))
    machine_type = snr_match.group("machine").lower()

    # Check both {snr}_dB_{machine}/{machine}/id_XX/{normal|abnormal}/file.wav
    # and {snr}_dB_{machine}/id_XX/{normal|abnormal}/file.wav
    idx = 1
    if len(parts) >= 5 and parts[1].lower() == machine_type:
        idx = 2

    if len(parts) <= idx + 2:
        return None

    id_part = parts[idx]
    label_part = parts[idx + 1].lower()
    if not ID_DIR_RE.match(id_part):
        return None
    if label_part == "normal":
        label = 0
    elif label_part == "abnormal":
        label = 1
    else:
        return None

    return snr_db, machine_type, id_part.lower(), label


def validate_wav_file(
    wav_path: Path,
    data_cfg: DataConfig,
) -> tuple[int, float, int, str, bool, str]:
    """Validate audio readability, sample rate, duration, channels, and finite samples."""
    issues: list[str] = []
    file_hash = sha256_file(wav_path)
    try:
        audio, sr = sf.read(wav_path, dtype="float32", always_2d=True)
    except Exception as exc:
        return 0, 0.0, 0, file_hash, False, f"corrupt_unreadable:{type(exc).__name__}"

    n_samples, n_channels = audio.shape
    if n_samples == 0:
        return n_channels, 0.0, int(sr), file_hash, False, "empty_audio"

    duration_s = float(n_samples) / float(sr) if sr > 0 else 0.0

    if not np.all(np.isfinite(audio)):
        issues.append("non_finite_samples")
    if int(sr) != data_cfg.expected_sample_rate:
        issues.append(f"wrong_sample_rate:{sr}!={data_cfg.expected_sample_rate}")
    if abs(duration_s - data_cfg.expected_duration_s) > data_cfg.duration_tolerance_s:
        issues.append(
            f"wrong_duration:{duration_s:.3f}s(expected={data_cfg.expected_duration_s:.3f}s)"
        )
    if n_channels < 1:
        issues.append("zero_channels")
    elif n_channels != data_cfg.expected_channels:
        issues.append(f"unexpected_channels:{n_channels}!={data_cfg.expected_channels}")

    rms = float(np.sqrt(np.mean(np.square(audio))))
    if rms < data_cfg.min_rms_threshold:
        issues.append(f"silent_clip:rms={rms:.2e}")

    is_valid = len(issues) == 0
    return n_channels, duration_s, int(sr), file_hash, is_valid, ";".join(issues)


def build_manifest(
    data_root: Path,
    manifest_path: Path,
    data_cfg: DataConfig,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Scan ``data_root`` for WAV files, validate every clip, and write Parquet + CSV + issues."""
    if not data_root.exists():
        raise FileNotFoundError(f"Dataset root does not exist: {data_root}")

    wav_files = sorted(data_root.rglob("*.wav"))
    if not wav_files:
        raise FileNotFoundError(f"No .wav files found under {data_root}")

    records: list[ManifestRecord] = []
    unmatched_paths: list[str] = []

    for wav_path in wav_files:
        rel_posix = wav_path.relative_to(data_root).as_posix()
        parsed = parse_mimii_path(wav_path, data_root)
        if parsed is None:
            unmatched_paths.append(rel_posix)
            records.append(
                ManifestRecord(
                    path=rel_posix,
                    snr_db=-999,
                    machine_type="unknown",
                    machine_id="unknown",
                    label=-1,
                    n_channels=0,
                    duration_s=0.0,
                    sample_rate=0,
                    file_hash=sha256_file(wav_path),
                    is_valid=False,
                    issue="unmatched_mimii_path_layout",
                )
            )
            continue

        snr_db, machine_type, machine_id, label = parsed
        n_ch, duration_s, sr, file_hash, is_valid, issue = validate_wav_file(wav_path, data_cfg)
        records.append(
            ManifestRecord(
                path=rel_posix,
                snr_db=snr_db,
                machine_type=machine_type,
                machine_id=machine_id,
                label=label,
                n_channels=n_ch,
                duration_s=duration_s,
                sample_rate=sr,
                file_hash=file_hash,
                is_valid=is_valid,
                issue=issue,
            )
        )

    df = pd.DataFrame([asdict(r) for r in records], columns=MANIFEST_COLUMNS)

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    parquet_path = manifest_path.with_suffix(".parquet")
    csv_path = manifest_path.with_suffix(".csv")
    issues_path = manifest_path.parent / "manifest_issues.json"

    df.to_parquet(parquet_path, index=False)
    df.to_csv(csv_path, index=False)

    invalid_df = df[~df["is_valid"]]
    valid_df = df[df["is_valid"]]

    summary_counts: dict[str, Any] = {}
    if not valid_df.empty:
        grouped = (
            valid_df.groupby(["machine_type", "machine_id", "snr_db", "label"])
            .size()
            .reset_index(name="count")
        )
        for row in grouped.itertuples(index=False):
            key = f"{row.machine_type}/{row.machine_id}/{row.snr_db}dB"
            bucket = summary_counts.setdefault(key, {"normal": 0, "abnormal": 0})
            if int(row.label) == 0:
                bucket["normal"] += int(row.count)
            else:
                bucket["abnormal"] += int(row.count)

    report: dict[str, Any] = {
        "data_root": str(data_root),
        "total_files_scanned": int(len(df)),
        "valid_files": int(len(valid_df)),
        "invalid_files": int(len(invalid_df)),
        "unmatched_layout_files": len(unmatched_paths),
        "manifest_hash": sha256_file(parquet_path),
        "valid_counts_by_group": summary_counts,
        "issues": invalid_df[["path", "issue"]].to_dict(orient="records"),
    }
    issues_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    logger.info(
        "Built manifest: total=%d valid=%d invalid=%d -> %s",
        len(df),
        len(valid_df),
        len(invalid_df),
        parquet_path,
    )
    if len(invalid_df) > 0:
        logger.warning(
            "Flagged %d invalid/unexpected WAV files; see %s",
            len(invalid_df),
            issues_path,
        )

    return df, report


def load_manifest(manifest_path: Path) -> pd.DataFrame:
    """Load manifest from parquet or CSV."""
    if manifest_path.suffix.lower() == ".csv" and manifest_path.exists():
        return pd.read_csv(manifest_path)
    parquet_path = manifest_path.with_suffix(".parquet")
    if parquet_path.exists():
        return pd.read_parquet(parquet_path)
    csv_path = manifest_path.with_suffix(".csv")
    if csv_path.exists():
        return pd.read_csv(csv_path)
    raise FileNotFoundError(f"Manifest not found at {parquet_path} or {csv_path}")
