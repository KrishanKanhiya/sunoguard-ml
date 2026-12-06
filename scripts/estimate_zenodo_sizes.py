"""Query lightweight Zenodo record 3384388 metadata to compute MIMII download & disk needs."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from sunoguard.data.downloader import fetch_zenodo_archives


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    archives = fetch_zenodo_archives("3384388")
    existing_raw_gb = (
        sum(p.stat().st_size for p in (repo_root / "data" / "raw").rglob("*") if p.is_file()) / 1e9
        if (repo_root / "data" / "raw").exists()
        else 0.0
    )
    usage = shutil.disk_usage(repo_root)
    free_gb = usage.free / 1e9

    rows = [
        {
            "filename": a.filename,
            "machine_type": a.machine_type,
            "snr_db": a.snr_db,
            "archive_gb": round(a.size_bytes / 1e9, 3),
        }
        for a in sorted(archives, key=lambda x: (x.machine_type, x.snr_db))
    ]
    missing_rows = [
        r for r in rows if not (r["machine_type"] in ("fan", "slider") and r["snr_db"] == 6)
    ]
    summary = {
        "free_disk_gb": round(free_gb, 2),
        "existing_raw_gb": round(existing_raw_gb, 2),
        "total_all_12_archives_gb": round(sum(r["archive_gb"] for r in rows), 2),
        "remaining_10_archives_for_full_expansion_gb": round(
            sum(r["archive_gb"] for r in missing_rows), 2
        ),
        "remaining_valve_pump_6db_only_gb": round(
            sum(
                r["archive_gb"]
                for r in missing_rows
                if r["machine_type"] in ("valve", "pump") and r["snr_db"] == 6
            ),
            2,
        ),
        "archives": rows,
    }
    out_path = repo_root / "reports" / "zenodo_download_sizes.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
