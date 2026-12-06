"""Generic versioned release packager for SunoGuard models (`artifacts/release/vX.Y.Z/`)."""

from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import typer

from sunoguard.utils.repro import get_environment_metadata, sha256_file

app = typer.Typer(add_completion=False, no_args_is_help=True)


def build_versioned_release(
    *,
    exported_dir: Path,
    version: str,
    release_root: Path = Path("artifacts/release"),
    fallback_exported_dir: Path | None = None,
    config_path: Path | None = None,
    notes: str = "",
) -> Path:
    """Package validated exported bundles into immutable release `vX.Y.Z/` with SHA-256sums."""
    norm_ver = version if version.startswith("v") else f"v{version}"
    if norm_ver == "v1.0.0":
        raise ValueError("Refusing to modify immutable release v1.0.0; pick a newer version.")

    dest_dir = release_root / norm_ver
    if dest_dir.exists():
        raise FileExistsError(
            f"Release directory {dest_dir} already exists; "
            "refusing overwrite to preserve immutability."
        )

    src_cards = sorted(exported_dir.rglob("model_card.json"))
    if not src_cards:
        raise FileNotFoundError(f"No model_card.json files found under {exported_dir}")

    fallback_cards = (
        sorted(fallback_exported_dir.rglob("model_card.json"))
        if fallback_exported_dir is not None and fallback_exported_dir.exists()
        else []
    )

    models_dest = dest_dir / "models"
    models_dest.mkdir(parents=True, exist_ok=True)
    packaged_scopes: list[dict[str, Any]] = []

    for card_path in [*src_cards, *fallback_cards]:
        card = json.loads(card_path.read_text(encoding="utf-8"))
        m_type = str(card["machine_type"])
        m_id = str(card["machine_id"])
        gran = str(card.get("granularity", "per_machine_id"))
        sub_rel = (
            Path(m_type) / "per_machine_type"
            if gran == "per_machine_type" or m_id == "all"
            else Path(m_type) / m_id
        )
        bundle_out = models_dest / sub_rel
        bundle_out.mkdir(parents=True, exist_ok=True)

        bundle_src = card_path.parent
        for fname in ("model.ts.pt", "model.onnx", "scaler.json", "model_card.json"):
            src_file = bundle_src / fname
            if src_file.exists():
                shutil.copy2(src_file, bundle_out / fname)

        packaged_scopes.append(
            {
                "scope": card.get("scope", f"{m_type}/{m_id}"),
                "granularity": gran,
                "model_type": card["model_type"],
                "model_version": card["model_version"],
                "bundle_relpath": (Path("models") / sub_rel).as_posix(),
            }
        )

    manifest = {
        "release_version": norm_ver.lstrip("v"),
        "created_at": datetime.now(tz=UTC).isoformat(),
        "environment": get_environment_metadata(),
        "training_config": {"path": str(config_path) if config_path else None},
        "notes": notes,
        "packaged_scopes": packaged_scopes,
    }
    manifest_path = dest_dir / "release_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Emit sorted Checksums compatible with `sha256sum -c CHECKSUMS.sha256`
    all_files = sorted(
        p for p in dest_dir.rglob("*") if p.is_file() and p.name != "CHECKSUMS.sha256"
    )
    checksum_lines = [
        f"{sha256_file(p)}  {p.relative_to(dest_dir).as_posix()}" for p in all_files
    ]
    (dest_dir / "CHECKSUMS.sha256").write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")
    return dest_dir


@app.command()
def main(
    exported_dir: Path = typer.Option(..., "--exported-dir"),
    version: str = typer.Option(..., "--version"),
    release_root: Path = typer.Option(Path("artifacts/release"), "--release-root"),
    fallback_exported_dir: Path | None = typer.Option(None, "--fallback-exported-dir"),
    config_path: Path | None = typer.Option(None, "--config-path"),
    notes: str = typer.Option("", "--notes"),
) -> None:
    out = build_versioned_release(
        exported_dir=exported_dir,
        version=version,
        release_root=release_root,
        fallback_exported_dir=fallback_exported_dir,
        config_path=config_path,
        notes=notes,
    )
    typer.echo(f"Packaged release at {out}")


if __name__ == "__main__":
    app()
