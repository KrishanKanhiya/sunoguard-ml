"""Phase 7 tests: versioned release packager, immutable v1.0.0 guard, and type-fallback API."""

from __future__ import annotations

import hashlib
import io
import json
import shutil
import sys
from pathlib import Path

import httpx
import numpy as np
import pytest
import soundfile as sf
from alembic import command
from alembic.config import Config as AlembicConfig
from scripts.build_release import build_versioned_release

from sunoguard.config import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_ROOT = REPO_ROOT.parent / "backend"
if BACKEND_ROOT.exists() and str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

V1_RELEASE_DIR = REPO_ROOT / "artifacts" / "release" / "v1.0.0"


def _make_wav(duration_s: float = 2.0, sr: int = 16000) -> bytes:
    n = int(duration_s * sr)
    t = np.arange(n, dtype=np.float32) / float(sr)
    wave = (0.04 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, wave, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def test_phase7_configs_validate_cleanly() -> None:
    """Verify both Phase 7 configs load through strict Pydantic validation."""
    fb_cfg = load_config(REPO_ROOT / "configs" / "fan_slider_6db_p3_per_type.yaml")
    assert fb_cfg.training.granularity == "per_machine_type"
    assert fb_cfg.features.clip_norm_mode == "clip_dc"

    exp_cfg = load_config(REPO_ROOT / "configs" / "phase7_valve_pump_cross_snr.yaml")
    assert set(exp_cfg.download.machine_types) == {"valve", "pump", "fan", "slider"}
    assert exp_cfg.download.snr_dbs == [-6, 0, 6]


def test_build_versioned_release_and_checksums(tmp_path: Path) -> None:
    """Test release builder creates vX.Y.Z with valid SHA-256 sums and guards v1.0.0."""
    exported_mock = tmp_path / "exported"
    id00 = exported_mock / "fan" / "id_00"
    id00.mkdir(parents=True)
    for fname in ("model.ts.pt", "model.onnx", "scaler.json", "model_card.json"):
        shutil.copy2(V1_RELEASE_DIR / "models" / "fan" / "id_00" / fname, id00 / fname)

    fb_mock = tmp_path / "fallback" / "fan" / "per_machine_type"
    fb_mock.mkdir(parents=True)
    for fname in ("model.ts.pt", "model.onnx", "scaler.json"):
        shutil.copy2(V1_RELEASE_DIR / "models" / "fan" / "id_00" / fname, fb_mock / fname)
    fb_card = json.loads(
        (V1_RELEASE_DIR / "models" / "fan" / "id_00" / "model_card.json").read_text()
    )
    fb_card["granularity"] = "per_machine_type"
    fb_card["machine_id"] = "all"
    fb_card["scope"] = "fan"
    fb_card["model_version"] = "v1.1.0-fan-per_type"
    (fb_mock / "model_card.json").write_text(json.dumps(fb_card, indent=2), encoding="utf-8")

    rel_root = tmp_path / "release"
    with pytest.raises(ValueError, match="Refusing to modify immutable release v1.0.0"):
        build_versioned_release(
            exported_dir=exported_mock, version="v1.0.0", release_root=rel_root
        )

    out_dir = build_versioned_release(
        exported_dir=exported_mock,
        fallback_exported_dir=tmp_path / "fallback",
        version="v1.1.0",
        release_root=rel_root,
        notes="Phase 7 fallback verification",
    )
    assert (out_dir / "models" / "fan" / "id_00" / "model.onnx").exists()
    assert (out_dir / "models" / "fan" / "per_machine_type" / "model.onnx").exists()

    checksum_lines = (out_dir / "CHECKSUMS.sha256").read_text(encoding="utf-8").strip().splitlines()
    assert len(checksum_lines) == 9
    for line in checksum_lines:
        expected_hex, rel_path = line.split("  ", 1)
        actual_hex = hashlib.sha256((out_dir / rel_path).read_bytes()).hexdigest()
        assert actual_hex == expected_hex

    with pytest.raises(FileExistsError):
        build_versioned_release(
            exported_dir=exported_mock, version="v1.1.0", release_root=rel_root
        )


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.mark.anyio
async def test_api_type_fallback_routing_and_confidence(tmp_path: Path) -> None:
    """Verify unseen machine_model_id uses type fallback only when allow_type_fallback=True."""
    pytest.importorskip("sunoguard_api")
    from sunoguard_api.config import APISettings
    from sunoguard_api.main import create_app

    fb_dir = tmp_path / "fb_release" / "models" / "fan" / "per_machine_type"
    fb_dir.mkdir(parents=True)
    for fname in ("model.ts.pt", "model.onnx", "scaler.json"):
        shutil.copy2(V1_RELEASE_DIR / "models" / "fan" / "id_00" / fname, fb_dir / fname)
    fb_card = json.loads(
        (V1_RELEASE_DIR / "models" / "fan" / "id_00" / "model_card.json").read_text()
    )
    fb_card["granularity"] = "per_machine_type"
    fb_card["machine_id"] = "all"
    fb_card["scope"] = "fan"
    fb_card["model_version"] = "v1.1.0-fan-per_type"
    (fb_dir / "model_card.json").write_text(json.dumps(fb_card, indent=2), encoding="utf-8")

    db_file = tmp_path / "fb_api.db"
    cfg = AlembicConfig(str(BACKEND_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(BACKEND_ROOT / "sunoguard_api" / "alembic"))
    cfg.set_main_option("sqlalchemy.url", f"sqlite+aiosqlite:///{db_file.as_posix()}")
    command.upgrade(cfg, "head")

    settings = APISettings(
        database_url=f"sqlite+aiosqlite:///{db_file.as_posix()}",
        release_dir=V1_RELEASE_DIR,
        fallback_release_dir=tmp_path / "fb_release",
        upload_dir=tmp_path / "uploads",
        plots_dir=tmp_path / "plots",
        verify_release_checksums=True,
        allow_type_fallback=True,
        use_onnx=True,
        api_keys=["fb-key"],
    )
    app = create_app(settings)
    headers = {"X-API-Key": "fb-key"}
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client,
    ):
        m = await client.post(
            "/v1/machines",
            headers=headers,
            json={"name": "Unseen Fan Unit", "machine_type": "fan", "machine_model_id": "id_99"},
        )
        assert m.status_code == 201
        resp = await client.post(
            "/v1/analyze",
            headers=headers,
            data={"machine_id": m.json()["id"]},
            files={"file": ("probe.wav", _make_wav(2.0), "audio/wav")},
        )
        assert resp.status_code == 201
        payload = resp.json()
        assert payload["confidence"] == "lower_type_fallback"
        assert payload["model_version"] == "v1.1.0-fan-per_type"
