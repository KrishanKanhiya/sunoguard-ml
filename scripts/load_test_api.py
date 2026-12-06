"""Benchmark warm preloaded FastAPI /v1/analyze latency & throughput."""

from __future__ import annotations

import asyncio
import io
import json
import sqlite3
import sys
import tempfile
import time
from pathlib import Path

import httpx
import numpy as np
import soundfile as sf
from alembic import command
from alembic.config import Config as AlembicConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_ROOT = REPO_ROOT.parent / "backend"
if BACKEND_ROOT.exists() and str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from sunoguard_api.config import APISettings  # noqa: E402
from sunoguard_api.main import create_app  # noqa: E402

V1_RELEASE_DIR = REPO_ROOT / "artifacts" / "release" / "v1.0.0"
SPLITS_PATH = REPO_ROOT / "data" / "splits" / "splits.json"


def _make_10s_wav_bytes() -> bytes:
    sr = 16000
    t = np.arange(10 * sr, dtype=np.float32) / float(sr)
    wave = (0.05 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, wave, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _init_sqlite_db(db_path: Path) -> None:
    cfg = AlembicConfig(str(BACKEND_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(BACKEND_ROOT / "sunoguard_api" / "alembic"))
    cfg.set_main_option("sqlalchemy.url", f"sqlite+aiosqlite:///{db_path.as_posix()}")
    command.upgrade(cfg, "head")


async def run_load_test(n_requests: int = 30, concurrency: int = 4) -> dict[str, object]:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        db_file = tmp_path / "load_test.db"
        _init_sqlite_db(db_file)
        settings = APISettings(
            database_url=f"sqlite+aiosqlite:///{db_file.as_posix()}",
            release_dir=V1_RELEASE_DIR,
            upload_dir=tmp_path / "uploads",
            plots_dir=tmp_path / "plots",
            verify_release_checksums=True,
            use_onnx=True,
            generate_plots=False,
            api_keys=["bench-key"],
            rate_limit_requests=10_000,
            rate_limit_window_s=60,
            inference_workers=4,
        )
        wav_source = "synthetic_10s_mono"
        wav_bytes: bytes | None = None
        if SPLITS_PATH.exists():
            splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
            raw_root = REPO_ROOT / "data" / "raw"
            items = splits.get("per_machine_id", {}).get("fan/id_00", {}).get("test", [])
            for item in items:
                if int(item.get("label", -1)) == 0:
                    p = raw_root / str(item["path"])
                    if p.exists():
                        wav_bytes = p.read_bytes()
                        wav_source = f"real_heldout:{p.name}"
                        break
        if wav_bytes is None:
            wav_bytes = _make_10s_wav_bytes()

        app = create_app(settings)
        headers = {"X-API-Key": "bench-key"}
        e2e_ms: list[float] = []
        infer_ms: list[float] = []

        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://bench"
            ) as client,
        ):
            m = await client.post(
                "/v1/machines",
                headers=headers,
                json={"name": "Bench Fan", "machine_type": "fan", "machine_model_id": "id_00"},
            )
            m.raise_for_status()
            machine_id = m.json()["id"]

            # Warmup (2 requests)
            for _ in range(2):
                w = await client.post(
                    "/v1/analyze",
                    headers=headers,
                    data={"machine_id": machine_id},
                    files={"file": ("warm.wav", wav_bytes, "audio/wav")},
                )
                w.raise_for_status()

            sem = asyncio.Semaphore(concurrency)

            async def _one(idx: int) -> None:
                async with sem:
                    t0 = time.perf_counter()
                    resp = await client.post(
                        "/v1/analyze",
                        headers=headers,
                        data={"machine_id": machine_id},
                        files={"file": (f"bench_{idx}.wav", wav_bytes, "audio/wav")},
                    )
                    dt = (time.perf_counter() - t0) * 1000.0
                    resp.raise_for_status()
                    e2e_ms.append(dt)
                    infer_ms.append(float(resp.json()["latency_ms"]))

            wall_t0 = time.perf_counter()
            await asyncio.gather(*[_one(i) for i in range(n_requests)])
            wall_s = time.perf_counter() - wall_t0

        with sqlite3.connect(db_file) as conn:
            persisted = int(conn.execute("SELECT COUNT(*) FROM analyses").fetchone()[0])

        return {
            "wav_source": wav_source,
            "n_requests": n_requests,
            "concurrency": concurrency,
            "persisted_analyses": persisted,
            "throughput_rps": round(n_requests / wall_s, 2),
            "e2e_p50_ms": round(float(np.percentile(e2e_ms, 50)), 2),
            "e2e_p95_ms": round(float(np.percentile(e2e_ms, 95)), 2),
            "e2e_mean_ms": round(float(np.mean(e2e_ms)), 2),
            "inference_p50_ms": round(float(np.percentile(infer_ms, 50)), 2),
            "inference_p95_ms": round(float(np.percentile(infer_ms, 95)), 2),
        }


def main() -> None:
    result = asyncio.run(run_load_test(n_requests=30, concurrency=4))
    out_path = REPO_ROOT / "reports" / "api_load_test.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
