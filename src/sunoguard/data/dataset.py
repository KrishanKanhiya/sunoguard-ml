"""Memory-efficient PyTorch Dataset and deterministic DataLoader builders."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from sunoguard.config import AppConfig
from sunoguard.data.augmentations import TrainAudioAugmentor
from sunoguard.features.extractor import (
    FeatureExtractor,
    FeatureScaler,
    extract_patches,
    stack_frames,
)
from sunoguard.utils.repro import seed_worker


@dataclass(frozen=True)
class ClipSample:
    """Flattened index entry mapping a sample unit (frame/patch) back to its clip."""

    clip_idx: int
    unit_idx: int


def _count_units_for_frames(n_frames: int, representation: str, cfg: AppConfig) -> int:
    if representation == "frames":
        eff = max(n_frames, cfg.features.frame_stack)
        return ((eff - cfg.features.frame_stack) // cfg.features.frame_stride) + 1
    eff = max(n_frames, cfg.features.patch_frames)
    starts = list(range(0, eff - cfg.features.patch_frames + 1, cfg.features.patch_hop_frames))
    if starts[-1] + cfg.features.patch_frames < eff:
        starts.append(eff - cfg.features.patch_frames)
    return len(starts)


class MIMIIDataset(Dataset[tuple[torch.Tensor, dict[str, Any]]]):
    """PyTorch Dataset backed by config-hashed .npz shards with train-only augmentations.

    Uses lazy unit slicing from compact (n_mels, n_frames) log-mel tensors and a
    per-clip augmentation refresh budget so 10-second MIMII clips train quickly without
    re-decoding WAV files on every individual frame/patch access.
    """

    def __init__(
        self,
        shard_path: Path,
        cfg: AppConfig,
        scaler: FeatureScaler,
        is_train: bool = False,
        clip_level: bool = False,
        data_root: Path | None = None,
        seed: int = 42,
    ) -> None:
        self.shard_path = shard_path
        self.cfg = cfg
        self.scaler = scaler
        self.is_train = is_train
        self.clip_level = clip_level
        self.data_root = data_root or cfg.paths.data_root
        self.seed = seed

        with np.load(shard_path) as data:
            mel_batch = data["log_mels"]
            mel_lengths = data["mel_lengths"]
            self.log_mels: list[torch.Tensor] = [
                torch.from_numpy(mel_batch[i, :, : int(mel_lengths[i])].copy())
                for i in range(mel_batch.shape[0])
            ]
            self.labels: list[int] = [int(x) for x in data["labels"].tolist()]
            self.snrs: list[int] = [int(x) for x in data["snrs"].tolist()]
            self.machine_ids: list[str] = [str(x) for x in data["machine_ids"].tolist()]
            self.paths: list[str] = [str(x) for x in data["paths"].tolist()]

        if self.is_train and any(lbl != 0 for lbl in self.labels):
            raise ValueError(f"Training shard {shard_path} contains abnormal labels!")

        self.extractor = FeatureExtractor(cfg.features, scaler=scaler)
        self.augmentor = (
            TrainAudioAugmentor(cfg.augmentation, sample_rate=cfg.features.sample_rate)
            if is_train and cfg.augmentation.enabled
            else None
        )

        self._unit_index: list[ClipSample] = []
        self._units_per_clip: list[int] = []
        self._aug_clip_cache: dict[int, tuple[torch.Tensor, int]] = {}

        if not self.clip_level:
            for clip_idx, mel in enumerate(self.log_mels):
                n_units = _count_units_for_frames(
                    int(mel.shape[1]), cfg.features.representation, cfg
                )
                self._units_per_clip.append(n_units)
                for u_idx in range(n_units):
                    self._unit_index.append(ClipSample(clip_idx=clip_idx, unit_idx=u_idx))

    def _mel_to_units(self, log_mel_norm: np.ndarray) -> np.ndarray:
        if self.cfg.features.representation == "frames":
            return stack_frames(
                log_mel_norm,
                frame_stack=self.cfg.features.frame_stack,
                frame_stride=self.cfg.features.frame_stride,
            )
        return extract_patches(
            log_mel_norm,
            patch_frames=self.cfg.features.patch_frames,
            patch_hop_frames=self.cfg.features.patch_hop_frames,
        )

    def _slice_single_unit(self, mel: torch.Tensor, unit_idx: int) -> torch.Tensor:
        """Extract one stacked frame or 2D patch directly without materializing all units."""
        mel_np = mel.numpy()
        if self.cfg.features.representation == "frames":
            fs = self.cfg.features.frame_stack
            stride = self.cfg.features.frame_stride
            if mel_np.shape[1] < fs:
                mel_np = np.pad(mel_np, ((0, 0), (0, fs - mel_np.shape[1])), mode="edge")
            start = unit_idx * stride
            vec = mel_np[:, start : start + fs].T.reshape(-1)
            return torch.from_numpy(np.ascontiguousarray(vec, dtype=np.float32))

        pf = self.cfg.features.patch_frames
        hop = self.cfg.features.patch_hop_frames
        if mel_np.shape[1] < pf:
            mel_np = np.pad(mel_np, ((0, 0), (0, pf - mel_np.shape[1])), mode="edge")
        n_frames = mel_np.shape[1]
        starts = list(range(0, n_frames - pf + 1, hop))
        if starts[-1] + pf < n_frames:
            starts.append(n_frames - pf)
        s = starts[min(unit_idx, len(starts) - 1)]
        patch = mel_np[:, s : s + pf][None, :, :]
        return torch.from_numpy(np.ascontiguousarray(patch, dtype=np.float32))

    def __len__(self) -> int:
        if self.clip_level:
            return len(self.log_mels)
        return len(self._unit_index)

    def _get_augmented_clip_mel(self, clip_idx: int, rng: np.random.Generator) -> torch.Tensor:
        """Refresh a clip's augmented log-mel once per epoch-equivalent unit budget (in-RAM)."""
        assert self.augmentor is not None
        cached = self._aug_clip_cache.get(clip_idx)
        if cached is not None and cached[1] > 0:
            aug_mel, remaining = cached
            self._aug_clip_cache[clip_idx] = (aug_mel, remaining - 1)
            return aug_mel

        mel_norm = self.log_mels[clip_idx].numpy()
        mel_aug = self.augmentor.augment_normalized_log_mel(
            mel_norm,
            rng,
            scaler_mean=self.scaler.mean,
            scaler_std=self.scaler.std,
            fmax=self.cfg.features.fmax,
        )
        aug_tensor = torch.from_numpy(mel_aug)
        budget = max(0, self._units_per_clip[clip_idx] - 1)
        self._aug_clip_cache[clip_idx] = (aug_tensor, budget)
        return aug_tensor

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, dict[str, Any]]:
        if self.clip_level:
            mel = self.log_mels[idx].numpy()
            units = torch.from_numpy(self._mel_to_units(mel))
            meta = {
                "clip_idx": idx,
                "label": self.labels[idx],
                "snr_db": self.snrs[idx],
                "machine_id": self.machine_ids[idx],
                "path": self.paths[idx],
            }
            return units, meta

        ref = self._unit_index[idx]
        if self.is_train and self.augmentor is not None:
            rng_seed = int(torch.randint(0, 2**31 - 1, (1,)).item())
            rng = np.random.default_rng(rng_seed)
            clip_mel = self._get_augmented_clip_mel(ref.clip_idx, rng)
            x = self._slice_single_unit(clip_mel, ref.unit_idx)
        else:
            x = self._slice_single_unit(self.log_mels[ref.clip_idx], ref.unit_idx)

        meta = {
            "clip_idx": ref.clip_idx,
            "label": self.labels[ref.clip_idx],
            "snr_db": self.snrs[ref.clip_idx],
            "machine_id": self.machine_ids[ref.clip_idx],
            "path": self.paths[ref.clip_idx],
        }
        return x, meta

    def iter_batches(
        self,
        batch_size: int,
        shuffle: bool,
        seed: int,
        clip_chunk_size: int = 400,
    ) -> Iterator[tuple[torch.Tensor, dict[str, Any]]]:
        """Yield vectorized mini-batches with bounded memory (<500 MB) per chunk."""
        n_clips = len(self.log_mels)
        if n_clips == 0:
            return

        rng = np.random.default_rng(seed)
        gen = torch.Generator()
        gen.manual_seed(seed)

        clip_order = rng.permutation(n_clips) if shuffle else np.arange(n_clips)

        for start in range(0, n_clips, clip_chunk_size):
            chunk_ids = clip_order[start : start + clip_chunk_size]
            unit_chunks: list[torch.Tensor] = []
            m_ids: list[str] = []
            snrs: list[int] = []
            labels: list[int] = []

            for c_idx in chunk_ids:
                mel_np = self.log_mels[int(c_idx)].numpy()
                if self.is_train and self.augmentor is not None:
                    mel_np = self.augmentor.augment_normalized_log_mel(
                        mel_np,
                        rng,
                        scaler_mean=self.scaler.mean,
                        scaler_std=self.scaler.std,
                        fmax=self.cfg.features.fmax,
                    )
                units = torch.from_numpy(self._mel_to_units(mel_np))
                n_u = int(units.shape[0])
                unit_chunks.append(units)
                m_ids.extend([self.machine_ids[int(c_idx)]] * n_u)
                snrs.extend([self.snrs[int(c_idx)]] * n_u)
                labels.extend([self.labels[int(c_idx)]] * n_u)

            all_units = torch.cat(unit_chunks, dim=0)
            n_units = int(all_units.shape[0])
            order = torch.randperm(n_units, generator=gen) if shuffle else torch.arange(n_units)

            for b_start in range(0, n_units, batch_size):
                idx = order[b_start : b_start + batch_size]
                idx_list = idx.tolist()
                batch_meta = {
                    "machine_id": [m_ids[i] for i in idx_list],
                    "snr_db": [snrs[i] for i in idx_list],
                    "label": torch.tensor([labels[i] for i in idx_list], dtype=torch.long),
                }
                yield all_units[idx], batch_meta


def make_dataloader(
    dataset: MIMIIDataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    seed: int,
    pin_memory: bool = False,
) -> DataLoader[tuple[torch.Tensor, dict[str, Any]]]:
    """Create a deterministic PyTorch DataLoader."""
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        worker_init_fn=seed_worker if num_workers > 0 else None,
        generator=generator,
        pin_memory=pin_memory,
        drop_last=False,
    )
