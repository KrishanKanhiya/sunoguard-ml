"""Leak-free dataset splitting and verification for MIMII."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sunoguard.config import SplitConfig
from sunoguard.utils.logging import get_logger
from sunoguard.utils.repro import sha256_file

logger = get_logger(__name__)


class SplitLeakageError(RuntimeError):
    """Raised when path, hash, or abnormal-label leakage is detected."""


def _allocate_counts(n_total: int, train_ratio: float, val_ratio: float) -> tuple[int, int, int]:
    if n_total < 3:
        raise ValueError(
            f"Need >= 3 normal clips per (machine_type, machine_id) to split; got {n_total}"
        )
    n_train = max(1, int(round(n_total * train_ratio)))
    n_val = max(1, int(round(n_total * val_ratio)))
    if n_train + n_val >= n_total:
        n_train = max(1, n_total - 2)
        n_val = 1
    n_test = n_total - n_train - n_val
    return n_train, n_val, n_test


def assert_no_leakage(
    split_records: dict[str, list[dict[str, Any]]],
    scope_name: str = "split",
) -> None:
    """Assert zero path overlap, zero hash overlap, and zero abnormal clips in train/val."""
    for part in ("train", "val"):
        abnormal_in_part = [r["path"] for r in split_records[part] if int(r["label"]) != 0]
        if abnormal_in_part:
            raise SplitLeakageError(
                f"[{scope_name}] Abnormal clips leaked into '{part}': {abnormal_in_part[:5]}"
            )

    parts = ("train", "val", "test")
    path_sets = {p: {str(r["path"]) for r in split_records[p]} for p in parts}
    hash_sets = {p: {str(r["file_hash"]) for r in split_records[p]} for p in parts}

    for i, left in enumerate(parts):
        for right in parts[i + 1 :]:
            path_overlap = path_sets[left] & path_sets[right]
            if path_overlap:
                sample = sorted(path_overlap)[:5]
                raise SplitLeakageError(
                    f"[{scope_name}] Path overlap between {left} and {right}: {sample}"
                )
            hash_overlap = hash_sets[left] & hash_sets[right]
            if hash_overlap:
                sample_h = sorted(hash_overlap)[:5]
                raise SplitLeakageError(
                    f"[{scope_name}] Hash overlap between {left} and {right}: {sample_h}"
                )


def _split_normal_by_hash_groups(
    normal_df: pd.DataFrame,
    split_cfg: SplitConfig,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Group normal clips by file_hash before splitting so duplicate files never cross splits."""
    ordered = normal_df.sort_values(["file_hash", "path"]).reset_index(drop=True)
    unique_hashes = ordered["file_hash"].drop_duplicates().to_numpy()
    n_groups = len(unique_hashes)
    n_train, n_val, _ = _allocate_counts(n_groups, split_cfg.train_ratio, split_cfg.val_ratio)

    perm = rng.permutation(n_groups)
    shuffled_hashes = unique_hashes[perm]

    train_hashes = set(shuffled_hashes[:n_train])
    val_hashes = set(shuffled_hashes[n_train : n_train + n_val])
    test_hashes = set(shuffled_hashes[n_train + n_val :])

    train_df = ordered[ordered["file_hash"].isin(train_hashes)].copy()
    val_df = ordered[ordered["file_hash"].isin(val_hashes)].copy()
    test_df = ordered[ordered["file_hash"].isin(test_hashes)].copy()
    return train_df, val_df, test_df


def make_splits(
    manifest_df: pd.DataFrame,
    manifest_path: Path,
    splits_dir: Path,
    split_cfg: SplitConfig,
    seed: int,
) -> dict[str, Any]:
    """Create leak-free, deterministic splits per machine ID and per machine type."""
    if "is_valid" in manifest_df.columns:
        valid_df = manifest_df[manifest_df["is_valid"]].copy()
        dropped = int((~manifest_df["is_valid"]).sum())
        if dropped > 0:
            logger.warning("Excluding %d invalid manifest entries from splits.", dropped)
    else:
        valid_df = manifest_df.copy()

    if valid_df.empty:
        raise ValueError("Cannot create splits from an empty valid manifest.")

    rng = np.random.default_rng(seed)
    per_machine_id: dict[str, dict[str, list[dict[str, Any]]]] = {}
    per_machine_type: dict[str, dict[str, list[dict[str, Any]]]] = {}

    cols = ["path", "snr_db", "machine_type", "machine_id", "label", "file_hash"]

    grouped = valid_df.sort_values(["machine_type", "machine_id", "path"]).groupby(
        ["machine_type", "machine_id"], sort=True
    )
    for (m_type, m_id), group_df in grouped:
        scope_key = f"{m_type}/{m_id}"
        normal_df = group_df[group_df["label"] == 0]
        abnormal_df = group_df[group_df["label"] == 1].sort_values("path")

        train_df, val_df, test_normal_df = _split_normal_by_hash_groups(normal_df, split_cfg, rng)

        if (
            split_cfg.balance_test_normal
            and len(abnormal_df) > 0
            and len(test_normal_df) > len(abnormal_df)
        ):
            chosen_idx = rng.choice(len(test_normal_df), size=len(abnormal_df), replace=False)
            test_normal_df = test_normal_df.iloc[np.sort(chosen_idx)].copy()

        test_df = pd.concat([test_normal_df, abnormal_df], ignore_index=True)

        scope_splits = {
            "train": train_df[cols].to_dict(orient="records"),
            "val": val_df[cols].to_dict(orient="records"),
            "test": test_df[cols].to_dict(orient="records"),
        }
        assert_no_leakage(scope_splits, scope_name=scope_key)
        per_machine_id[scope_key] = scope_splits

    # Split per machine_type using hash-grouped normal clips across the full machine_type
    # so even if two IDs ever shared identical audio hashes, zero hash overlap can occur.
    for m_type, type_df in valid_df.sort_values(["machine_type", "path"]).groupby(
        "machine_type", sort=True
    ):
        normal_df = type_df[type_df["label"] == 0]
        abnormal_df = type_df[type_df["label"] == 1].sort_values("path")
        train_df, val_df, test_normal_df = _split_normal_by_hash_groups(normal_df, split_cfg, rng)
        if (
            split_cfg.balance_test_normal
            and len(abnormal_df) > 0
            and len(test_normal_df) > len(abnormal_df)
        ):
            chosen_idx = rng.choice(len(test_normal_df), size=len(abnormal_df), replace=False)
            test_normal_df = test_normal_df.iloc[np.sort(chosen_idx)].copy()
        test_df = pd.concat([test_normal_df, abnormal_df], ignore_index=True)
        type_splits = {
            "train": train_df[cols].to_dict(orient="records"),
            "val": val_df[cols].to_dict(orient="records"),
            "test": test_df[cols].to_dict(orient="records"),
        }
        assert_no_leakage(type_splits, scope_name=f"machine_type:{m_type}")
        per_machine_type[str(m_type)] = type_splits

    manifest_parquet = manifest_path.with_suffix(".parquet")
    manifest_hash = sha256_file(manifest_parquet) if manifest_parquet.exists() else "in-memory"

    summary: dict[str, Any] = {}
    for key, sdict in {**per_machine_id, **per_machine_type}.items():
        test_abn = sum(1 for r in sdict["test"] if int(r["label"]) == 1)
        test_norm = sum(1 for r in sdict["test"] if int(r["label"]) == 0)
        summary[key] = {
            "train_normal": len(sdict["train"]),
            "val_normal": len(sdict["val"]),
            "test_normal": test_norm,
            "test_abnormal": test_abn,
        }

    payload: dict[str, Any] = {
        "seed": seed,
        "manifest_hash": manifest_hash,
        "split_config": split_cfg.model_dump(mode="json"),
        "per_machine_id": per_machine_id,
        "per_machine_type": per_machine_type,
        "summary": summary,
    }

    splits_dir.mkdir(parents=True, exist_ok=True)
    splits_file = splits_dir / "splits.json"
    summary_file = splits_dir / "splits_summary.json"
    splits_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    summary_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    logger.info(
        "Persisted leak-free splits for %d machine IDs (%d machine types) -> %s",
        len(per_machine_id),
        len(per_machine_type),
        splits_file,
    )
    return payload


def load_splits(splits_dir: Path) -> dict[str, Any]:
    """Load persisted splits.json and verify no leakage before returning."""
    splits_file = splits_dir / "splits.json"
    if not splits_file.exists():
        raise FileNotFoundError(f"Splits file not found: {splits_file}")
    payload: dict[str, Any] = json.loads(splits_file.read_text(encoding="utf-8"))
    for key, rec in payload.get("per_machine_id", {}).items():
        assert_no_leakage(rec, scope_name=key)
    for key, rec in payload.get("per_machine_type", {}).items():
        assert_no_leakage(rec, scope_name=f"machine_type:{key}")
    return payload
