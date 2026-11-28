"""Reproducibility, hashing, and runtime environment metadata helpers."""

from __future__ import annotations

import hashlib
import importlib.metadata
import os
import platform
import random
import subprocess
from pathlib import Path
from typing import Any

import numpy as np


def set_global_seed(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy, and PyTorch RNGs and configure deterministic execution."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)

        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            # warn_only=True avoids hard crashes on ops lacking deterministic CUDA kernels.
            torch.use_deterministic_algorithms(True, warn_only=True)
    except (OSError, ImportError):
        # Allows non-PyTorch Stage A commands (manifest/splits/features) when torch DLLs
        # are unavailable in the host environment.
        pass


def seed_worker(worker_id: int) -> None:
    """Deterministic DataLoader worker initialization function."""
    import torch

    _ = worker_id
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file using buffered streaming reads."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def sha256_bytes(data: bytes) -> str:
    """Compute SHA-256 hex digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def get_git_hash(cwd: Path | None = None) -> str:
    """Return current HEAD commit hash or 'unknown' when outside a git repo."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(cwd) if cwd else None,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        return result.stdout.strip()
    except (subprocess.SubprocessError, OSError):
        return "unknown"


def get_environment_metadata(cwd: Path | None = None) -> dict[str, Any]:
    """Collect runtime versions and git commit hash for experiment provenance."""
    packages = [
        "torch",
        "numpy",
        "scipy",
        "librosa",
        "soundfile",
        "pandas",
        "scikit-learn",
        "pydantic",
    ]
    versions: dict[str, str] = {}
    for pkg in packages:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "not-installed"
    cuda_available = False
    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
    except (OSError, ImportError):
        cuda_available = False

    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "git_hash": get_git_hash(cwd),
        "cuda_available": cuda_available,
        "packages": versions,
    }
