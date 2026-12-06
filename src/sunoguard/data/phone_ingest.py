"""Leak-free session-grouped ingestion for real smartphone recordings."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import soundfile as sf

from sunoguard.features.extractor import AudioValidationError, load_mono_audio
from sunoguard.utils.logging import get_logger

logger = get_logger(__name__)

REQUIRED_COLUMNS = {
    "clip_path",
    "machine_type",
    "machine_model_id",
    "unit_name",
    "session_id",
    "split_role",
    "label",
}
VALID_MACHINE_TYPES = {"fan", "slider", "valve", "pump"}
VALID_ROLES = {"calibration", "eval"}
VALID_LABELS = {"normal", "abnormal"}


@dataclass
class IngestedClip:
    clip_path: str
    machine_type: str
    machine_model_id: str
    unit_name: str
    session_id: str
    split_role: str
    label: str
    duration_s: float
    original_sr: int
    phone_model: str
    distance_m: str
    mic_orientation: str
    notes: str


def ingest_phone_recordings(
    metadata_csv: Path,
    output_manifest_path: Path = Path("artifacts/real_phone/phone_manifest.json"),
    *,
    target_sr: int = 16000,
    min_duration_s: float = 0.5,
    min_calibration_duration_s: float = 180.0,
) -> dict[str, Any]:
    """Validate real-phone metadata CSV + WAVs and emit a session-disjoint manifest."""
    if not metadata_csv.exists():
        raise FileNotFoundError(f"Metadata CSV not found: {metadata_csv}")

    base_dir = metadata_csv.parent
    valid_clips: list[IngestedClip] = []
    rejected: list[dict[str, str]] = []
    sessions_by_unit_role: dict[tuple[str, str], dict[str, set[str]]] = defaultdict(
        lambda: {"calibration": set(), "eval": set()}
    )

    with metadata_csv.open("r", encoding="utf-8", newline="") as f:
        # Skip comment lines while preserving header cleanly
        lines = [line for line in f if line.strip() and not line.lstrip().startswith("#")]
    if not lines:
        raise ValueError(
            f"Metadata CSV '{metadata_csv}' contains no active rows (only header/comments)."
        )

    reader = csv.DictReader(lines)
    if reader.fieldnames is None or not REQUIRED_COLUMNS.issubset(set(reader.fieldnames)):
        missing = sorted(REQUIRED_COLUMNS - set(reader.fieldnames or []))
        raise ValueError(f"Metadata CSV missing required columns: {missing}")

    for row_idx, row in enumerate(reader, start=1):
        raw_clip = (row.get("clip_path") or "").strip()
        m_type = (row.get("machine_type") or "").strip()
        m_id = (row.get("machine_model_id") or "").strip()
        unit_name = (row.get("unit_name") or "").strip()
        session_id = (row.get("session_id") or "").strip()
        split_role = (row.get("split_role") or "").strip().lower()
        label = (row.get("label") or "").strip().lower()

        if m_type not in VALID_MACHINE_TYPES:
            raise ValueError(f"Row {row_idx}: invalid machine_type '{m_type}'")
        if split_role not in VALID_ROLES:
            raise ValueError(f"Row {row_idx}: invalid split_role '{split_role}'")
        if label not in VALID_LABELS:
            raise ValueError(f"Row {row_idx}: invalid label '{label}'")
        if split_role == "calibration" and label != "normal":
            raise ValueError(
                f"Row {row_idx}: leakage blocked - calibration row must have label='normal', "
                f"got '{label}'."
            )
        if not session_id or not unit_name:
            raise ValueError(f"Row {row_idx}: unit_name and session_id must be non-empty.")

        clip_path = Path(raw_clip)
        if not clip_path.is_absolute() and not clip_path.exists():
            alt = base_dir / raw_clip
            if alt.exists():
                clip_path = alt
        if not clip_path.exists():
            rejected.append({"clip_path": raw_clip, "reason": "file_not_found"})
            continue

        try:
            orig_sr = int(sf.info(str(clip_path)).samplerate)
            waveform = load_mono_audio(
                clip_path,
                target_sr=target_sr,
                min_duration_s=min_duration_s,
            )
            dur_s = float(waveform.shape[0]) / float(target_sr)
        except AudioValidationError as exc:
            rejected.append({"clip_path": str(clip_path), "reason": str(exc)})
            continue

        scope_key = (f"{m_type}/{m_id}", unit_name)
        sessions_by_unit_role[scope_key][split_role].add(session_id)
        valid_clips.append(
            IngestedClip(
                clip_path=str(clip_path.resolve()),
                machine_type=m_type,
                machine_model_id=m_id,
                unit_name=unit_name,
                session_id=session_id,
                split_role=split_role,
                label=label,
                duration_s=round(dur_s, 3),
                original_sr=orig_sr,
                phone_model=(row.get("phone_model") or "").strip(),
                distance_m=(row.get("distance_m") or "").strip(),
                mic_orientation=(row.get("mic_orientation") or "").strip(),
                notes=(row.get("notes") or "").strip(),
            )
        )

    # Enforce strict session disjointness between calibration and eval per physical unit
    for (scope, unit_name), role_map in sessions_by_unit_role.items():
        overlap = role_map["calibration"].intersection(role_map["eval"])
        if overlap:
            raise ValueError(
                f"Leakage blocked for unit '{unit_name}' ({scope}): session_id(s) "
                f"{sorted(overlap)} appear in both calibration and eval."
            )

    units_summary: dict[str, Any] = {}
    for (scope, unit_name), role_map in sessions_by_unit_role.items():
        unit_key = f"{scope}::{unit_name}"
        unit_clips = [
            c
            for c in valid_clips
            if f"{c.machine_type}/{c.machine_model_id}" == scope and c.unit_name == unit_name
        ]
        cal_clips = [c for c in unit_clips if c.split_role == "calibration"]
        eval_norm = [c for c in unit_clips if c.split_role == "eval" and c.label == "normal"]
        eval_abn = [c for c in unit_clips if c.split_role == "eval" and c.label == "abnormal"]
        cal_dur = round(sum(c.duration_s for c in cal_clips), 3)
        units_summary[unit_key] = {
            "scope": scope,
            "unit_name": unit_name,
            "calibration_clip_count": len(cal_clips),
            "calibration_total_duration_s": cal_dur,
            "meets_min_calibration_duration": cal_dur + 1e-6 >= min_calibration_duration_s,
            "eval_normal_count": len(eval_norm),
            "eval_abnormal_count": len(eval_abn),
            "calibration_sessions": sorted(role_map["calibration"]),
            "eval_sessions": sorted(role_map["eval"]),
        }

    manifest = {
        "generated_at": datetime.now(tz=UTC).isoformat(),
        "source_metadata_csv": str(metadata_csv.resolve()),
        "total_valid_clips": len(valid_clips),
        "total_rejected_clips": len(rejected),
        "rejected": rejected,
        "min_calibration_duration_s": min_calibration_duration_s,
        "units": units_summary,
        "clips": [asdict(c) for c in valid_clips],
    }
    output_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    output_manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info(
        "Ingested %d valid phone clips (%d rejected) -> %s",
        len(valid_clips),
        len(rejected),
        output_manifest_path,
    )
    return manifest
