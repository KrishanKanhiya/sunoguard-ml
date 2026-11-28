"""Typer CLI entry points for SunoGuard ML pipeline."""

from __future__ import annotations

from pathlib import Path

import typer

from sunoguard.config import load_config
from sunoguard.data.downloader import download_mimii
from sunoguard.data.manifest import build_manifest, load_manifest
from sunoguard.data.splits import make_splits
from sunoguard.features.extractor import build_and_cache_features
from sunoguard.utils.logging import get_logger
from sunoguard.utils.repro import set_global_seed

app = typer.Typer(
    name="sunoguard",
    help="SunoGuard AI - Machine-Sound Anomaly Detection ML Pipeline",
    no_args_is_help=True,
)
logger = get_logger(__name__)


@app.command()
def download(
    config: Path = typer.Option(Path("configs/base.yaml"), "--config", help="Path to YAML config"),
    seed: int | None = typer.Option(None, "--seed", help="Override random seed"),
    data_root: Path | None = typer.Option(
        None,
        "--data-root",
        help="Use existing local MIMII folder (skips network download if present)",
    ),
    machine_type: list[str] | None = typer.Option(
        None, "--machine-type", help="Filter machine types (e.g., --machine-type valve)"
    ),
    snr: list[int] | None = typer.Option(
        None, "--snr", help="Filter SNR levels in dB (e.g., --snr 0 --snr 6)"
    ),
    skip_download: bool = typer.Option(
        False,
        "--skip-download",
        help="Skip HTTP download and only verify/extract archives found under --data-root",
    ),
) -> None:
    """Download MIMII archives from Zenodo 3384388 or verify/extract local archives."""
    cfg = load_config(config, seed=seed)
    set_global_seed(cfg.project.seed, cfg.project.deterministic)
    target_root = data_root or cfg.paths.data_root
    download_mimii(
        cfg=cfg.download,
        data_root=target_root,
        machine_types=machine_type,
        snr_dbs=snr,
        skip_download=skip_download,
    )


@app.command("build-manifest")
def build_manifest_cmd(
    config: Path = typer.Option(Path("configs/base.yaml"), "--config", help="Path to YAML config"),
    seed: int | None = typer.Option(None, "--seed", help="Override random seed"),
    data_root: Path | None = typer.Option(None, "--data-root", help="Override dataset root path"),
) -> None:
    """Scan MIMII WAV directory, validate audio files, and build manifest.parquet + CSV."""
    cfg = load_config(config, seed=seed)
    set_global_seed(cfg.project.seed, cfg.project.deterministic)
    root = data_root or cfg.paths.data_root
    build_manifest(data_root=root, manifest_path=cfg.paths.manifest_path, data_cfg=cfg.data)


@app.command("make-splits")
def make_splits_cmd(
    config: Path = typer.Option(Path("configs/base.yaml"), "--config", help="Path to YAML config"),
    seed: int | None = typer.Option(None, "--seed", help="Override random seed"),
) -> None:
    """Generate persisted leak-free train/val/test splits from manifest."""
    cfg = load_config(config, seed=seed)
    set_global_seed(cfg.project.seed, cfg.project.deterministic)
    manifest_df = load_manifest(cfg.paths.manifest_path)
    make_splits(
        manifest_df=manifest_df,
        manifest_path=cfg.paths.manifest_path,
        splits_dir=cfg.paths.splits_dir,
        split_cfg=cfg.data.split,
        seed=cfg.project.seed,
    )


@app.command("extract-features")
def extract_features_cmd(
    config: Path = typer.Option(Path("configs/base.yaml"), "--config", help="Path to YAML config"),
    seed: int | None = typer.Option(None, "--seed", help="Override random seed"),
    data_root: Path | None = typer.Option(None, "--data-root", help="Override dataset root path"),
    force: bool = typer.Option(False, "--force", help="Recompute features ignoring existing cache"),
) -> None:
    """Fit train-only normalization scalers and cache normalized log-mel shards to disk."""
    from sunoguard.data.splits import load_splits

    cfg = load_config(config, seed=seed)
    set_global_seed(cfg.project.seed, cfg.project.deterministic)
    splits_payload = load_splits(cfg.paths.splits_dir)
    root = data_root or cfg.paths.data_root
    build_and_cache_features(
        splits_payload=splits_payload,
        data_root=root,
        cache_dir=cfg.paths.cache_dir,
        artifacts_dir=cfg.paths.artifacts_dir,
        cfg=cfg.features,
        granularity=cfg.training.granularity,
        force=force,
    )


@app.command()
def train(
    config: Path = typer.Option(Path("configs/base.yaml"), "--config", help="Path to YAML config"),
    seed: int | None = typer.Option(None, "--seed", help="Override random seed"),
    scope: list[str] | None = typer.Option(
        None, "--scope", help="Filter scope(s), e.g., --scope valve/id_00 or --scope valve"
    ),
    override: list[str] | None = typer.Option(
        None, "--override", help="Config overrides, e.g., --override model.type=conv_ae"
    ),
    force_features: bool = typer.Option(
        False, "--force-features", help="Recompute feature cache before training"
    ),
) -> None:
    """Train unsupervised anomaly detector(s) and calibrate normal-only thresholds."""
    from sunoguard.data.splits import load_splits
    from sunoguard.training.trainer import Trainer

    cfg = load_config(config, seed=seed, overrides=override)
    set_global_seed(cfg.project.seed, cfg.project.deterministic)
    splits_payload = load_splits(cfg.paths.splits_dir)
    feature_index = build_and_cache_features(
        splits_payload=splits_payload,
        data_root=cfg.paths.data_root,
        cache_dir=cfg.paths.cache_dir,
        artifacts_dir=cfg.paths.artifacts_dir,
        cfg=cfg.features,
        granularity=cfg.training.granularity,
        force=force_features,
    )
    trainer = Trainer(cfg)
    results = trainer.train_all(
        feature_index=feature_index,
        manifest_hash=str(splits_payload.get("manifest_hash", "unknown")),
        scopes_filter=scope,
    )
    typer.echo(f"Completed {len(results)} training run(s).")


@app.command()
def evaluate(
    config: Path = typer.Option(Path("configs/base.yaml"), "--config", help="Path to YAML config"),
    seed: int | None = typer.Option(None, "--seed", help="Override random seed"),
    scope: list[str] | None = typer.Option(None, "--scope", help="Filter scope(s)"),
    override: list[str] | None = typer.Option(None, "--override", help="Config dot overrides"),
) -> None:
    """Run Stage C evaluation, robustness studies, and CPU latency benchmarks."""
    from sunoguard.evaluation.evaluator import evaluate_all

    cfg = load_config(config, seed=seed, overrides=override)
    set_global_seed(cfg.project.seed, cfg.project.deterministic)
    results = evaluate_all(cfg, scope_filter=scope)
    overall = results.get("aggregates", {}).get("overall", {})
    typer.echo(
        f"Evaluation complete | AUC_arith={overall.get('roc_auc_arith_mean', float('nan')):.4f}"
    )


@app.command()
def export(
    config: Path = typer.Option(Path("configs/base.yaml"), "--config", help="Path to YAML config"),
    seed: int | None = typer.Option(None, "--seed", help="Override random seed"),
    scope: list[str] | None = typer.Option(None, "--scope", help="Filter scope(s)"),
    override: list[str] | None = typer.Option(None, "--override", help="Config dot overrides"),
) -> None:
    """Export trained models as TorchScript, optional ONNX, and model_card.json."""
    from sunoguard.inference.exporter import export_all_runs

    cfg = load_config(config, seed=seed, overrides=override)
    set_global_seed(cfg.project.seed, cfg.project.deterministic)
    cards = export_all_runs(cfg, scope_filter=scope)
    typer.echo(f"Exported {len(cards)} model bundle(s).")


@app.command()
def report(
    config: Path = typer.Option(Path("configs/base.yaml"), "--config", help="Path to YAML config"),
    seed: int | None = typer.Option(None, "--seed", help="Override random seed"),
    override: list[str] | None = typer.Option(None, "--override", help="Config dot overrides"),
) -> None:
    """Generate Markdown and HTML evaluation reports from evaluation_results.json."""
    from sunoguard.evaluation.report import generate_report, load_evaluation_results

    cfg = load_config(config, seed=seed, overrides=override)
    set_global_seed(cfg.project.seed, cfg.project.deterministic)
    eval_dir = cfg.paths.reports_dir / cfg.training.granularity / cfg.model.type
    eval_json = eval_dir / "evaluation_results.json"
    if not eval_json.exists():
        raise FileNotFoundError(
            f"Evaluation results not found at {eval_json}; run 'sunoguard evaluate' first."
        )
    results = load_evaluation_results(eval_json)
    md_path, html_path = generate_report(results, eval_dir)
    typer.echo(f"Generated report: {md_path} and {html_path}")


if __name__ == "__main__":
    app()
