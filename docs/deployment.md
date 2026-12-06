# SunoGuard AI Deployment Guide

## 1. Prerequisites & Environment Matrix
- **Tested Python:** Python `3.11+` (`Dockerfile`, `../backend/Dockerfile.api`, GitHub Actions `3.11` & `3.12`) and Python `3.14.4` local WSL2 dev environment.
- **System Libraries:** `libsndfile1` (required by `soundfile`), `ffmpeg` (optional/codec helpers), `curl` (container healthcheck).
- **Database:** PostgreSQL 16+ (`postgresql+asyncpg://...`) via Alembic migrations (`0001_initial_schema`, `0002_calibration_and_alert_state`).

---

## 2. Docker Compose Production Stack (API + PostgreSQL)

1. Move into the sibling backend folder and copy `../backend/.env.example` to `../backend/.env`, replacing secrets:
   - `SUNOGUARD_API_KEYS`: Comma-separated production API keys (`openssl rand -hex 32`).
   - `SUNOGUARD_CORS_ORIGINS`: Exact allowed frontend origins.
   - `POSTGRES_PASSWORD`: Strong DB password.
2. Verify immutable release checksums before building/starting:
   ```bash
   (cd sunoguard-ml/artifacts/release/v1.0.0 && sha256sum -c CHECKSUMS.sha256)
   ```
3. Launch PostgreSQL + API from `../backend/` (automatically runs `alembic -c alembic.ini upgrade head`):
   ```bash
   cd ../backend
   docker compose up -d --build
   curl -fsS http://127.0.0.1:8000/v1/health
   curl -fsS http://127.0.0.1:8000/v1/ready
   ```

> [!NOTE]
> Verify GPU container availability when needed using NVIDIA Container Toolkit + `--gpus all` against CUDA images; `../backend/Dockerfile.api` targets lightweight CPU ONNX Runtime inference (`58.63 ms` inference p50, `16.60 req/s` E2E on real held-out 8-channel `fan/id_00` WAVs).

---

## 3. Release Model Packaging & Fallback Controls
- **Immutable `v1.0.0` (`18 MB`, 8 `per_machine_id` scopes):** Never modify `artifacts/release/v1.0.0/`.
- **Packaging Newer Releases:**
  ```bash
  python scripts/build_release.py \
    --exported-dir artifacts/phase3/exported \
    --fallback-exported-dir artifacts/phase7_fallback/exported \
    --version v1.1.0 \
    --notes "Includes clip_dc per_machine_type fallback bundles"
  ```
- **Type Fallback Flag:** Set `SUNOGUARD_ALLOW_TYPE_FALLBACK=false` (default strict) to require exact `machine_model_id` matches, or `true` with `SUNOGUARD_FALLBACK_RELEASE_DIR` / `per_machine_type` bundles to serve unseen unit IDs with `confidence="lower_type_fallback"`.
- **Distribution:** Do **not** commit binary `.pt`/`.onnx` bundles into plain Git history; use Git LFS or verified object storage gated by `CHECKSUMS.sha256` (`SUNOGUARD_VERIFY_RELEASE_CHECKSUMS=true`).

---

## 4. MIMII License Compliance (`CC BY-SA 4.0`)
Models trained on MIMII (`Zenodo 3384388`) derive from `CC BY-SA 4.0` audio. Review ShareAlike obligations with legal counsel before commercial SaaS distribution or proprietary redistribution of derived weights.
