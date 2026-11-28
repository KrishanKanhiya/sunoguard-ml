"""MIMII dataset downloader for Zenodo record 3384388 with resume and verification."""

from __future__ import annotations

import hashlib
import re
import tarfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests
from tqdm import tqdm

from sunoguard.config import DownloadConfig
from sunoguard.utils.logging import get_logger

logger = get_logger(__name__)

ZENODO_API_URL = "https://zenodo.org/api/records/{record_id}"
ARCHIVE_PATTERN = re.compile(
    r"^(?P<snr>-?\d+)_dB_(?P<machine>[a-zA-Z0-9_]+)\.(zip|tar\.gz|tgz)$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RemoteArchive:
    """Metadata for a single downloadable MIMII archive on Zenodo."""

    filename: str
    url: str
    size_bytes: int
    md5: str | None
    snr_db: int
    machine_type: str


def _parse_archive_metadata(file_entry: dict[str, Any]) -> RemoteArchive | None:
    filename = str(file_entry.get("key") or file_entry.get("filename") or "")
    match = ARCHIVE_PATTERN.match(filename)
    if not match:
        return None
    checksum_raw = str(file_entry.get("checksum", ""))
    md5 = checksum_raw.split(":", 1)[1] if checksum_raw.startswith("md5:") else None
    links = file_entry.get("links", {})
    url = str(links.get("self") or links.get("download") or "")
    if not url:
        return None
    return RemoteArchive(
        filename=filename,
        url=url,
        size_bytes=int(file_entry.get("size", 0)),
        md5=md5,
        snr_db=int(match.group("snr")),
        machine_type=match.group("machine").lower(),
    )


def fetch_zenodo_archives(
    record_id: str,
    machine_types: list[str] | None = None,
    snr_dbs: list[int] | None = None,
    timeout_s: int = 60,
) -> list[RemoteArchive]:
    """Query Zenodo record metadata and filter matching MIMII archives."""
    api_url = ZENODO_API_URL.format(record_id=record_id)
    logger.info("Fetching Zenodo metadata from %s", api_url)
    resp = requests.get(api_url, timeout=timeout_s)
    resp.raise_for_status()
    payload = resp.json()

    allowed_machines = {m.lower() for m in machine_types} if machine_types else None
    allowed_snrs = set(snr_dbs) if snr_dbs is not None else None

    archives: list[RemoteArchive] = []
    for entry in payload.get("files", []):
        archive = _parse_archive_metadata(entry)
        if archive is None:
            continue
        if allowed_machines is not None and archive.machine_type not in allowed_machines:
            continue
        if allowed_snrs is not None and archive.snr_db not in allowed_snrs:
            continue
        archives.append(archive)

    archives.sort(key=lambda a: (a.snr_db, a.machine_type))
    return archives


def md5_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute MD5 hex digest for Zenodo checksum verification."""
    hasher = hashlib.md5()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def verify_archive(path: Path, expected_size: int, expected_md5: str | None) -> bool:
    """Verify downloaded archive size and optional MD5 checksum."""
    if not path.exists():
        return False
    actual_size = path.stat().st_size
    if expected_size > 0 and actual_size != expected_size:
        logger.warning(
            "Size mismatch for %s: expected=%d actual=%d",
            path.name,
            expected_size,
            actual_size,
        )
        return False
    if expected_md5:
        actual_md5 = md5_file(path)
        if actual_md5.lower() != expected_md5.lower():
            logger.warning(
                "MD5 mismatch for %s: expected=%s actual=%s",
                path.name,
                expected_md5,
                actual_md5,
            )
            return False
    return True


def _safe_extract_zip(archive_path: Path, dest_dir: Path) -> None:
    resolved_dest = dest_dir.resolve()
    with zipfile.ZipFile(archive_path, "r") as zf:
        for member in zf.infolist():
            target = (resolved_dest / member.filename).resolve()
            if not str(target).startswith(str(resolved_dest)):
                raise ValueError(f"Unsafe zip member path detected: {member.filename}")
        zf.extractall(resolved_dest)


def _safe_extract_tar(archive_path: Path, dest_dir: Path) -> None:
    resolved_dest = dest_dir.resolve()
    with tarfile.open(archive_path, "r:*") as tf:
        for member in tf.getmembers():
            target = (resolved_dest / member.name).resolve()
            if not str(target).startswith(str(resolved_dest)):
                raise ValueError(f"Unsafe tar member path detected: {member.name}")
        tf.extractall(resolved_dest, filter="data")


def extract_archive(archive_path: Path, dest_dir: Path) -> None:
    """Extract a MIMII zip or tar archive safely into dest_dir."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    lower = archive_path.name.lower()
    logger.info("Extracting %s -> %s", archive_path.name, dest_dir)
    if lower.endswith(".zip"):
        _safe_extract_zip(archive_path, dest_dir)
    elif lower.endswith(".tar.gz") or lower.endswith(".tgz"):
        _safe_extract_tar(archive_path, dest_dir)
    else:
        raise ValueError(f"Unsupported archive format: {archive_path.name}")


def download_file_with_resume(
    url: str,
    dest_path: Path,
    expected_size: int = 0,
    resume: bool = True,
    timeout_s: int = 60,
) -> Path:
    """Stream download a file with HTTP Range resume support."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_suffix(dest_path.suffix + ".part")

    existing_bytes = part_path.stat().st_size if (resume and part_path.exists()) else 0
    headers: dict[str, str] = {}
    mode = "wb"
    if existing_bytes > 0:
        headers["Range"] = f"bytes={existing_bytes}-"
        mode = "ab"

    with requests.get(url, headers=headers, stream=True, timeout=timeout_s) as resp:
        if existing_bytes > 0 and resp.status_code == 200:
            # Server ignored Range header; restart clean download.
            existing_bytes = 0
            mode = "wb"
        resp.raise_for_status()

        total_size = expected_size or (
            existing_bytes + int(resp.headers.get("Content-Length", "0"))
        )
        with (
            part_path.open(mode) as out_file,
            tqdm(
                total=total_size if total_size > 0 else None,
                initial=existing_bytes,
                unit="B",
                unit_scale=True,
                desc=dest_path.name,
            ) as progress,
        ):
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    out_file.write(chunk)
                    progress.update(len(chunk))

    part_path.replace(dest_path)
    return dest_path


def download_mimii(
    cfg: DownloadConfig,
    data_root: Path,
    machine_types: list[str] | None = None,
    snr_dbs: list[int] | None = None,
    skip_download: bool = False,
) -> list[Path]:
    """Download, verify, and optionally extract MIMII archives into data_root.

    When ``skip_download=True`` (for manually downloaded archives under ``data_root``),
    existing archives in ``data_root / '_archives'`` or ``data_root`` are verified and extracted.
    """
    data_root.mkdir(parents=True, exist_ok=True)
    archives_dir = data_root / "_archives"
    archives_dir.mkdir(parents=True, exist_ok=True)

    selected_machines = machine_types or cfg.machine_types
    selected_snrs = snr_dbs if snr_dbs is not None else cfg.snr_dbs

    if skip_download:
        local_archives = sorted(
            [
                p
                for p in list(data_root.glob("*.zip"))
                + list(data_root.glob("*.tar.gz"))
                + list(archives_dir.glob("*.zip"))
                + list(archives_dir.glob("*.tar.gz"))
                if p.is_file()
            ]
        )
        if not local_archives:
            wav_count = sum(1 for _ in data_root.rglob("*.wav"))
            logger.info(
                "No archives found under %s; detected %d existing WAV files.",
                data_root,
                wav_count,
            )
            return []
        for arch in local_archives:
            if cfg.extract:
                extract_archive(arch, data_root)
        return local_archives

    remote_archives = fetch_zenodo_archives(
        record_id=cfg.zenodo_record_id,
        machine_types=selected_machines,
        snr_dbs=selected_snrs,
        timeout_s=cfg.timeout_s,
    )
    if not remote_archives:
        raise RuntimeError(
            f"No matching archives found on Zenodo record {cfg.zenodo_record_id} "
            f"for machines={selected_machines}, snrs={selected_snrs}"
        )

    downloaded: list[Path] = []
    for item in remote_archives:
        dest = archives_dir / item.filename
        if dest.exists() and (
            not cfg.verify_checksum or verify_archive(dest, item.size_bytes, item.md5)
        ):
            logger.info("Archive already present and verified: %s", dest.name)
        else:
            download_file_with_resume(
                url=item.url,
                dest_path=dest,
                expected_size=item.size_bytes,
                resume=cfg.resume,
                timeout_s=cfg.timeout_s,
            )
            if cfg.verify_checksum and not verify_archive(dest, item.size_bytes, item.md5):
                raise RuntimeError(f"Checksum/size verification failed for {dest}")
        if cfg.extract:
            extract_archive(dest, data_root)
        downloaded.append(dest)

    return downloaded
