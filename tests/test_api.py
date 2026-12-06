"""Comprehensive async FastAPI + Alembic + v1.0.0 inference API tests."""

from __future__ import annotations

import contextlib
import io
import json
import sqlite3
import sys
import uuid
from pathlib import Path

import httpx
import numpy as np
import pytest
import soundfile as sf
from alembic import command
from alembic.config import Config as AlembicConfig
from sqlalchemy import text

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_ROOT = REPO_ROOT.parent / "backend"
if BACKEND_ROOT.exists() and str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

sunoguard_api = pytest.importorskip("sunoguard_api")
from sunoguard_api.config import APISettings  # noqa: E402
from sunoguard_api.main import create_app  # noqa: E402

_ = sunoguard_api
V1_RELEASE_DIR = REPO_ROOT / "artifacts" / "release" / "v1.0.0"
SPLITS_PATH = REPO_ROOT / "data" / "splits" / "splits.json"


def _make_wav_bytes(
    duration_s: float = 2.0, sr: int = 16000, freq: float = 220.0, amp: float = 0.08
) -> bytes:
    n = int(round(duration_s * sr))
    t = np.arange(n, dtype=np.float32) / float(sr)
    rng = np.random.default_rng(42)
    wave = (amp * np.sin(2.0 * np.pi * freq * t) + 0.01 * amp * rng.standard_normal(n)).astype(
        np.float32
    )
    buf = io.BytesIO()
    sf.write(buf, wave, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _load_real_test_wavs(scope: str = "fan/id_00") -> tuple[Path, Path] | None:
    """Return (normal_wav, abnormal_wav) from held-out test split if local dataset exists."""
    if not SPLITS_PATH.exists():
        return None
    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    test_items = splits.get("per_machine_id", {}).get(scope, {}).get("test", [])
    raw_root = REPO_ROOT / "data" / "raw"
    norm_candidates = [
        raw_root / str(item["path"])
        for item in test_items
        if int(item.get("label", -1)) == 0 and (raw_root / str(item["path"])).exists()
    ]
    abn_candidates = [
        raw_root / str(item["path"])
        for item in test_items
        if int(item.get("label", -1)) == 1 and (raw_root / str(item["path"])).exists()
    ]
    if norm_candidates and abn_candidates:
        return norm_candidates[0], abn_candidates[0]
    return None


def _run_sqlite_alembic(db_path: Path) -> None:
    """Apply Alembic migrations cleanly to a SQLite database file."""
    cfg = AlembicConfig(str(BACKEND_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(BACKEND_ROOT / "sunoguard_api" / "alembic"))
    cfg.set_main_option("sqlalchemy.url", f"sqlite+aiosqlite:///{db_path.as_posix()}")
    command.upgrade(cfg, "head")


def test_alembic_postgresql_offline_sql_and_sqlite_upgrade(tmp_path: Path) -> None:
    """Verify PostgreSQL DDL generation via --sql and real SQLite migration upgrade."""
    sql_out = io.StringIO()
    pg_cfg = AlembicConfig(str(BACKEND_ROOT / "alembic.ini"))
    pg_cfg.set_main_option(
        "script_location", str(BACKEND_ROOT / "sunoguard_api" / "alembic")
    )
    pg_cfg.set_main_option(
        "sqlalchemy.url", "postgresql+asyncpg://sunoguard:sunoguard@localhost:5432/sunoguard"
    )
    with contextlib.redirect_stdout(sql_out):
        command.upgrade(pg_cfg, "head", sql=True)
    ddl = sql_out.getvalue()
    for expected_table in (
        "CREATE TABLE machines",
        "CREATE TABLE model_versions",
        "CREATE TABLE recordings",
        "CREATE TABLE analyses",
        "CREATE TABLE alerts",
        "CREATE TABLE calibration_sessions",
        "CREATE TABLE calibration_clips",
        "CREATE TABLE machine_calibrations",
    ):
        assert expected_table in ddl

    db_file = tmp_path / "test_migrate.db"
    _run_sqlite_alembic(db_file)
    with sqlite3.connect(db_file) as conn:
        tables = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
    assert {
        "machines",
        "model_versions",
        "recordings",
        "analyses",
        "alerts",
        "calibration_sessions",
        "calibration_clips",
        "machine_calibrations",
    }.issubset(tables)


def _make_test_settings(tmp_path: Path, **overrides: object) -> APISettings:
    db_file = tmp_path / "api_test.db"
    _run_sqlite_alembic(db_file)
    params: dict[str, object] = {
        "database_url": f"sqlite+aiosqlite:///{db_file.as_posix()}",
        "release_dir": V1_RELEASE_DIR,
        "upload_dir": tmp_path / "uploads",
        "plots_dir": tmp_path / "plots",
        "verify_release_checksums": True,
        "use_onnx": True,
        "generate_plots": False,
        "api_keys": ["test-secret-key"],
        "rate_limit_requests": 200,
        "rate_limit_window_s": 60,
        "calibration_min_duration_s": 180.0,
        "calibration_max_duration_s": 300.0,
        "max_duration_s": 120.0,
        "alert_debounce_count": 2,
        "allow_uncalibrated_alerts": False,
    }
    params.update(overrides)
    return APISettings(**params)  # type: ignore[arg-type]


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.mark.anyio
async def test_health_ready_models_and_auth(tmp_path: Path) -> None:
    """Verify health, ready with 8 v1.0.0 models & 33 checksums, and API key auth."""
    settings = _make_test_settings(tmp_path)
    app = create_app(settings)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client,
    ):
        h = await client.get("/v1/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"
        assert "X-Request-ID" in h.headers

        r = await client.get("/v1/ready")
        assert r.status_code == 200
        r_json = r.json()
        assert r_json["status"] == "ready"
        assert r_json["models_loaded"] == 8
        assert r_json["release_version"] == "1.0.0"
        assert r_json["db_reachable"] is True
        assert r_json["checksums_verified_count"] == 33

        unauth = await client.get("/v1/models")
        assert unauth.status_code == 401
        bad_auth = await client.get("/v1/models", headers={"X-API-Key": "wrong-key"})
        assert bad_auth.status_code == 403

        m_resp = await client.get("/v1/models", headers={"X-API-Key": "test-secret-key"})
        assert m_resp.status_code == 200
        models = m_resp.json()
        assert len(models) == 8
        by_scope = {row["scope"]: row for row in models}
        assert "weak_clean_auc" in by_scope["fan/id_00"]["weak_scope_flags"]
        assert any(
            "small_val_normal" in f for f in by_scope["slider/id_04"]["weak_scope_flags"]
        )

        metrics_resp = await client.get("/metrics")
        assert metrics_resp.status_code == 200
        assert "sunoguard_models_loaded 8" in metrics_resp.text


@pytest.mark.anyio
async def test_analyze_happy_path_history_and_errors(tmp_path: Path) -> None:
    """Test real held-out WAV inference, persistence, history pagination, and 4xx error mapping."""
    settings = _make_test_settings(tmp_path, max_upload_bytes=250_000, max_duration_s=15.0)
    app = create_app(settings)
    headers = {"X-API-Key": "test-secret-key"}
    real_pair = _load_real_test_wavs("fan/id_00")

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client,
    ):
        # Register fan/id_00
        c_resp = await client.post(
            "/v1/machines",
            headers=headers,
            json={
                "name": "Exhaust Fan #1",
                "machine_type": "fan",
                "machine_model_id": "id_00",
                "location": "Bay A",
            },
        )
        assert c_resp.status_code == 201
        machine_id = c_resp.json()["id"]

        # Analyze real held-out normal & abnormal WAVs if available, else synthetic
        if real_pair is not None:
            norm_path, abn_path = real_pair
            norm_bytes = norm_path.read_bytes()
            settings.max_upload_bytes = max(
                settings.max_upload_bytes, len(norm_bytes) + 100_000
            )
            abn_bytes = abn_path.read_bytes()
            settings.max_upload_bytes = max(
                settings.max_upload_bytes, len(abn_bytes) + 100_000
            )
        else:
            norm_bytes = _make_wav_bytes(duration_s=2.0, freq=220.0, amp=0.05)
            abn_bytes = _make_wav_bytes(duration_s=2.0, freq=3500.0, amp=0.5)

        res_n = await client.post(
            "/v1/analyze",
            headers=headers,
            data={"machine_id": machine_id},
            files={"file": ("normal.wav", norm_bytes, "audio/wav")},
        )
        assert res_n.status_code == 201
        n_json = res_n.json()
        assert n_json["machine_id"] == machine_id
        assert n_json["calibration_state"] == "uncalibrated"
        assert n_json["confidence"] == "standard_weak_scope"
        assert n_json["alert_raised"] is False

        res_a = await client.post(
            "/v1/analyze",
            headers=headers,
            data={"machine_id": machine_id},
            files={"file": ("abnormal.wav", abn_bytes, "audio/wav")},
        )
        assert res_a.status_code == 201
        a_json = res_a.json()
        # Uncalibrated alert suppression when allow_uncalibrated_alerts=False
        assert a_json["alert_raised"] is False
        if real_pair is not None:
            from sunoguard.inference.predictor import predict

            expected = predict(
                real_pair[1],
                machine_type="fan",
                machine_id="id_00",
                exported_dir=V1_RELEASE_DIR / "models",
                use_onnx=True,
                generate_plots=False,
            )
            assert abs(a_json["anomaly_score"] - expected["anomaly_score"]) <= 1e-4
            assert a_json["status"] == expected["status"]

        # History & global analyses endpoints + machine PATCH/DELETE check
        hist = await client.get(f"/v1/machines/{machine_id}/history", headers=headers)
        assert hist.status_code == 200
        assert hist.json()["total"] == 2

        all_an = await client.get(
            "/v1/analyses", headers=headers, params={"machine_id": machine_id}
        )
        assert all_an.status_code == 200
        assert len(all_an.json()) == 2
        detail = await client.get(f"/v1/analyses/{a_json['analysis_id']}", headers=headers)
        assert detail.status_code == 200
        assert len(detail.json()["per_frame_errors"]) > 0
        assert detail.json()["recording_name"] == "abnormal.wav"

        patched = await client.patch(
            f"/v1/machines/{machine_id}",
            headers=headers,
            json={"location": "Bay B — Deck 2"},
        )
        assert patched.status_code == 200
        assert patched.json()["location"] == "Bay B — Deck 2"

        temp_m = await client.post(
            "/v1/machines",
            headers=headers,
            json={"name": "Disposable Fan", "machine_type": "fan", "machine_model_id": "id_06"},
        )
        assert temp_m.status_code == 201
        del_m = await client.delete(f"/v1/machines/{temp_m.json()['id']}", headers=headers)
        assert del_m.status_code == 204

        # Unknown UUID -> 404
        missing = await client.post(
            "/v1/analyze",
            headers=headers,
            data={"machine_id": str(uuid.uuid4())},
            files={"file": ("ok.wav", _make_wav_bytes(1.0), "audio/wav")},
        )
        assert missing.status_code == 404

        # Unsupported scope (valve before Phase 7 expansion) -> 404
        v_resp = await client.post(
            "/v1/machines",
            headers=headers,
            json={"name": "Valve 1", "machine_type": "valve", "machine_model_id": "id_00"},
        )
        assert v_resp.status_code == 201
        v_an = await client.post(
            "/v1/analyze",
            headers=headers,
            data={"machine_id": v_resp.json()["id"]},
            files={"file": ("ok.wav", _make_wav_bytes(1.0), "audio/wav")},
        )
        assert v_an.status_code == 404

        # Corrupt bytes -> 422
        bad_wav = await client.post(
            "/v1/analyze",
            headers=headers,
            data={"machine_id": machine_id},
            files={"file": ("bad.wav", b"not-a-valid-wav-file", "audio/wav")},
        )
        assert bad_wav.status_code == 422

        # Silent audio -> 422
        silent_buf = io.BytesIO()
        sf.write(silent_buf, np.zeros(16000, dtype=np.float32), 16000, format="WAV")
        silent_resp = await client.post(
            "/v1/analyze",
            headers=headers,
            data={"machine_id": machine_id},
            files={"file": ("silent.wav", silent_buf.getvalue(), "audio/wav")},
        )
        assert silent_resp.status_code == 422

        # Too short audio (0.05s) -> 422
        short_resp = await client.post(
            "/v1/analyze",
            headers=headers,
            data={"machine_id": machine_id},
            files={"file": ("short.wav", _make_wav_bytes(duration_s=0.05), "audio/wav")},
        )
        assert short_resp.status_code == 422

        # Wrong extension -> 415
        txt_resp = await client.post(
            "/v1/analyze",
            headers=headers,
            data={"machine_id": machine_id},
            files={"file": ("notes.txt", b"hello", "text/plain")},
        )
        assert txt_resp.status_code == 415

        # Excess duration (> 15.0s) -> 422
        settings.max_upload_bytes = 10_000_000
        long_resp = await client.post(
            "/v1/analyze",
            headers=headers,
            data={"machine_id": machine_id},
            files={"file": ("long.wav", _make_wav_bytes(duration_s=18.0), "audio/wav")},
        )
        assert long_resp.status_code == 422

        # Oversized payload -> 413
        settings.max_upload_bytes = 500
        big_resp = await client.post(
            "/v1/analyze",
            headers=headers,
            data={"machine_id": machine_id},
            files={"file": ("big.wav", _make_wav_bytes(duration_s=1.0), "audio/wav")},
        )
        assert big_resp.status_code == 413


@pytest.mark.anyio
async def test_calibration_workflow_debounced_alerts_rollback_and_drift(tmp_path: Path) -> None:
    """Test 3-5 min calibration flow, alert debounce + ack, rollback, drift, and rate limit."""
    settings = _make_test_settings(tmp_path, rate_limit_requests=60, rate_limit_window_s=60)
    app = create_app(settings)
    headers = {"X-API-Key": "test-secret-key"}

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client,
    ):
        c_resp = await client.post(
            "/v1/machines",
            headers=headers,
            json={"name": "Cooling Fan #2", "machine_type": "fan", "machine_model_id": "id_02"},
        )
        assert c_resp.status_code == 201
        machine_id = c_resp.json()["id"]

        # 1. Start calibration session
        st_resp = await client.post(
            f"/v1/machines/{machine_id}/calibration/start",
            headers=headers,
            json={"device_metadata": {"phone": "Pixel 7", "distance_m": 0.5}},
        )
        assert st_resp.status_code == 201
        session_id = st_resp.json()["session_id"]

        # Reject abnormal label in calibration
        abn_cal = await client.post(
            f"/v1/machines/{machine_id}/calibration/clips",
            headers=headers,
            data={"session_id": session_id, "label": "abnormal"},
            files={"file": ("cal0.wav", _make_wav_bytes(duration_s=10.0), "audio/wav")},
        )
        assert abn_cal.status_code == 422

        # Upload 19 x 10s healthy clips (190s >= 180s min duration) with realistic steady fan noise
        n_samp = 10 * 16000
        t_arr = np.arange(n_samp, dtype=np.float32) / 16000.0
        for idx in range(19):
            rng_c = np.random.default_rng(100 + idx)
            steady_wave = (
                0.03 * rng_c.standard_normal(n_samp)
                + 0.015 * np.sin(2.0 * np.pi * 180.0 * t_arr)
            ).astype(np.float32)
            h_buf = io.BytesIO()
            sf.write(h_buf, steady_wave, 16000, format="WAV", subtype="PCM_16")
            clip_resp = await client.post(
                f"/v1/machines/{machine_id}/calibration/clips",
                headers=headers,
                data={"session_id": session_id, "label": "healthy"},
                files={"file": (f"cal_{idx}.wav", h_buf.getvalue(), "audio/wav")},
            )
            assert clip_resp.status_code == 201
            assert clip_resp.json()["ready_to_finalize"] is (idx >= 17)

        fin_resp = await client.post(
            f"/v1/machines/{machine_id}/calibration/finalize",
            headers=headers,
            json={"session_id": session_id},
        )
        assert fin_resp.status_code == 200
        fin_json = fin_resp.json()
        assert fin_json["calibration_status"] == "calibrated"
        assert fin_json["calibration"]["clip_count"] == 19
        assert fin_json["calibration"]["total_duration_s"] >= 189.0

        # 2. Force anomalous clips (impulsive knocking + high-frequency chirp spikes)
        t_anom = np.arange(5 * 16000, dtype=np.float32) / 16000.0
        impulses = ((np.arange(5 * 16000) % 2000) < 40).astype(np.float32)
        chirp = np.sin(2.0 * np.pi * (800.0 + 1200.0 * t_anom) * t_anom).astype(np.float32)
        anom_wave = np.clip(0.8 * impulses + 0.5 * chirp, -0.95, 0.95).astype(np.float32)
        a_buf = io.BytesIO()
        sf.write(a_buf, anom_wave, 16000, format="WAV", subtype="PCM_16")
        screech_bytes = a_buf.getvalue()
        a1 = await client.post(
            "/v1/analyze",
            headers=headers,
            data={"machine_id": machine_id},
            files={"file": ("anom1.wav", screech_bytes, "audio/wav")},
        )
        assert a1.status_code == 201
        assert a1.json()["status"] in ("Warning", "Critical")
        # Debounce requires 2 consecutive anomalous clips
        assert a1.json()["alert_raised"] is False

        a2 = await client.post(
            "/v1/analyze",
            headers=headers,
            data={"machine_id": machine_id},
            files={"file": ("anom2.wav", screech_bytes, "audio/wav")},
        )
        assert a2.status_code == 201
        assert a2.json()["status"] in ("Warning", "Critical")
        assert a2.json()["alert_raised"] is True
        alert_id = a2.json()["alert_id"]
        assert alert_id is not None

        # List & Ack alert
        al_list = await client.get(
            "/v1/alerts", headers=headers, params={"acknowledged": "false"}
        )
        assert al_list.status_code == 200
        assert len(al_list.json()) == 1
        ack_resp = await client.post(
            f"/v1/alerts/{alert_id}/ack",
            headers=headers,
            json={"acknowledged_by": "plant_tech_1"},
        )
        assert ack_resp.status_code == 200
        assert ack_resp.json()["acknowledged"] is True

        # 3. Drift endpoint check after >= 3 analyses
        _ = await client.post(
            "/v1/analyze",
            headers=headers,
            data={"machine_id": machine_id},
            files={"file": ("anom3.wav", screech_bytes, "audio/wav")},
        )
        drift_resp = await client.get(f"/v1/machines/{machine_id}/drift", headers=headers)
        assert drift_resp.status_code == 200
        assert drift_resp.json()["sample_count"] == 3
        assert drift_resp.json()["drift_detected"] is True

        # 4. Rollback clears active calibration overlay back to uncalibrated
        rb_resp = await client.post(
            f"/v1/machines/{machine_id}/calibration/rollback", headers=headers
        )
        assert rb_resp.status_code == 200
        assert rb_resp.json()["calibration_status"] == "uncalibrated"
        assert rb_resp.json()["active_calibration"] is None

        # Verify rate limit triggers cleanly
        settings.rate_limit_requests = 2
        app.state.rate_limiter.max_requests = 2
        app.state.rate_limiter._hits.clear()
        assert (await client.get("/v1/models", headers=headers)).status_code == 200
        assert (await client.get("/v1/models", headers=headers)).status_code == 200
        assert (await client.get("/v1/models", headers=headers)).status_code == 429
        _ = text("SELECT 1")


def test_production_cors_rejects_wildcard() -> None:
    with pytest.raises(ValueError, match="Wildcard CORS origin"):
        APISettings(environment="production", cors_origins=["*"])
