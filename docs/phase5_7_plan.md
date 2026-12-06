# SunoGuard AI — Phases 5–7 Implementation Plan

- **Created:** 2026-12-03
- **Verified Step 0 Baseline:**
  - `artifacts/release/v1.0.0/CHECKSUMS.sha256`: `33/33` files `OK` (`fan` + `slider`, `id_00`, `id_02`, `id_04`, `id_06`, `dense_ae`, `clip_dc`, `mean_std(1.5, 3.0)`).
  - `make lint` (`ruff`): `All checks passed!`
  - `make typecheck` (`mypy --strict`): `Success: no issues found in 48 source files`
  - `make test` (`pytest`): `25 passed` (plus `make smoke` verified cleanly).

---

## 1. Phase Breakdown & Files to Create / Modify

### Phase 5 — FastAPI + PostgreSQL Backend
1. **Package (`src/sunoguard/api/`):**
   - `pyproject.toml`: add `[project.optional-dependencies].api` (`fastapi`, `uvicorn[standard]`, `sqlalchemy[asyncio]`, `asyncpg`, `alembic`, `python-multipart`, `httpx`, `aiosqlite`).
   - `src/sunoguard/api/config.py`: Pydantic v2 `Settings` (`API_KEYS`, `DATABASE_URL`, `RELEASE_DIR`, `UPLOAD_DIR`, `MAX_UPLOAD_BYTES`, `RATE_LIMIT_*`, `CORS_ORIGINS`, `DEBOUNCE_COUNT`, `ALLOW_UNCALIBRATED_ALERTS`, `ALLOW_TYPE_FALLBACK`).
   - `src/sunoguard/api/models_registry.py`: `ModelRegistry` that verifies `CHECKSUMS.sha256` at startup (`lifespan`), preloads all `v1.0.0` `ort.InferenceSession` + `FeatureScaler` + `model_card.json` bundles in memory, and executes warm CPU scoring without per-request model reload.
   - `src/sunoguard/inference/predictor.py`: extract/expose a reusable preloaded-bundle scoring helper so `ModelRegistry` shares identical chunking, mel extraction, `clip_dc`, top-k aggregation, and `score_to_health` / `classify_status` math with `predict()`.
   - `src/sunoguard/api/db.py`, `models_orm.py`, and `alembic/`:
     - Initial migration (`0001_initial_schema.py`) implementing `src/sunoguard/inference/schema.sql` identically (`machines`, `model_versions`, `recordings`, `analyses`, `alerts`, and `(machine_id, created_at)` / alert indexes).
     - Overlay migration (`0002_calibration_and_alert_state.py`) adding `calibration_sessions`, `calibration_clips`, `machine_calibrations` (supporting re-calibration and rollback), `calibration_status` / `consecutive_anomalous_count` on `machines`, and `confidence` / overlay metadata on `analyses`.
   - `src/sunoguard/api/schemas.py`, `deps.py`, `security.py`, `services/{inference,alerts,calibration}.py`, and `routers/{health,models,machines,analyze,alerts,calibration}.py`:
     - All required endpoints (`/health`, `/ready`, `/v1/models`, `/v1/machines`, `/v1/analyze`, `/v1/machines/{id}/history`, `/v1/alerts`, `/v1/alerts/{id}/ack`, `/v1/machines/{id}/calibration/{start,clips,finalize,rollback}`, plus calibration status `GET`).
     - Typed errors: `CorruptAudioError`/`SilentAudioError`/`TooShortAudioError` -> `422`; unknown `machine_id` / `FileNotFoundError` -> `404`; oversized upload -> `413`; bad content type -> `415`.
     - Security: `X-API-Key` header auth on `/v1/*`, per-client sliding-window rate limiter, CORS, request-ID structured logging (no stack traces leaked), sandboxed UUID upload storage.
   - Packaging & Tests: `Dockerfile.api` (non-root `python:3.11-slim`), `docker-compose.yml`, `.env.example`, `Makefile` (`api-dev`, `api-test`, `compose-up`), `tests/test_api.py`, `scripts/load_test_api.py`.

### Phase 6 — On-Site Calibration & Real-Phone Validation Tooling
1. `docs/real_phone_protocol.md` & `data/real_phone/metadata_template.csv` — recording SOP, CSV metadata schema (`device,os,machine_type,machine_id,room,position,label,date`, plus session ID), placement guidelines.
2. `docs/calibration_ux.md` — end-to-end UX state machine (record -> upload -> validate 3–5 min healthy duration -> finalize -> baseline confirmed / error states / rollback).
3. `src/sunoguard/data/phone_ingest.py` + `sunoguard ingest-phone` CLI — audio validation, MIMII-compatible real-phone manifest builder, recording-session-grouped leak-free splits.
4. `src/sunoguard/evaluation/real_phone.py` + `sunoguard evaluate-real` CLI — evaluates `v1.0.0` under (a) clean thresholds, (b) 3–5 min healthy on-site calibration, and (c) `phone_stress.py` simulation; compares simulated vs measured drift (`reports/phase6/real_phone_report.{md,json}`).
5. Weak-scope remediation study (`fan/id_00`, `fan/id_04`) using existing `6 dB` validation data (epoch/model/aggregation/ensemble comparison) with honest negative or positive `v1.1.0` recommendation.
6. Synthetic fixture tests (`tests/test_phase6_phone_tools.py`, explicitly labeled as synthetic test fixture) + human-in-the-loop recording checklist before any real-phone report claim.

### Phase 7 — Expansion, CI/CD & Hardening
1. `.github/workflows/ci.yml` & `.github/workflows/release.yml` — matrix (`3.11`, `3.12`) ruff/mypy/pytest/smoke, Docker build, `CHECKSUMS.sha256` gate, `pip-audit` / dependency hygiene, tag-gated API image push.
2. Unknown-machine fallback: train & evaluate `per_machine_type` `DenseAutoencoder` **with `clip_dc`** (`configs/fan_slider_6db_p3_per_type.yaml`), wire gated fallback (`allow_type_fallback`) marking responses `"confidence": "lower_type_fallback"`.
3. Drift monitoring & Prometheus `/metrics`: `machine_drift` rolling stats + `GET /v1/machines/{id}/drift` + `GET /metrics` (latency histogram/summary, request counts, error counts, alert counts).
4. Versioning & release tooling: `scripts/build_release.py` (generic `vX.Y.Z` bundle builder + `CHECKSUMS.sha256`) + DB `model_versions` activation/rollback endpoints or migration script.
5. Dataset expansion (`valve`, `pump`, `-6 dB`, `0 dB` configs + size/command proposal gated on user approval before downloading GBs from Zenodo).
6. Load/soak test, `docs/deployment.md`, `docs/runbook.md`, updated `README.md` & `CHANGELOG.md`.

---

## 2. Contract Gaps & Environment Risks
1. **Gap (`docs/api_contract_notes.md` vs Phase 5 Prompt):**
   - `api_contract_notes.md` notes `v1.0.0` bundles live at `artifacts/release/v1.0.0/models`, require `machine_id`, and `predictor.py` currently reloads ONNX sessions per call (`541 ms`). Phase 5 fixes per-call reload in `ModelRegistry` while preserving identical scoring outputs.
   - `schema.sql` lacks tables for multi-step calibration overlays (`start`/`clips`/`finalize`/rollback) and per-machine alert debounce counters; Alembic `0002` extends `schema.sql` cleanly without altering `0001`.
2. **Environment Risk — Docker Absent on Host:** Neither Windows (`WINDOWS_DOCKER=MISSING`) nor WSL2 Ubuntu (`which docker` empty) currently has Docker installed. Live `docker compose up` and container image builds cannot be executed in this environment and will be documented with exact host verification commands; PostgreSQL (`postgresql` / `psycopg` / `asyncpg`) or SQLite fallback will be checked for running real DB + Alembic tests in WSL2.
3. **Human-in-the-Loop Gates:** Real phone audio recordings (Phase 6) and multi-GB Zenodo MIMII `valve`/`pump`/`-6`/`0 dB` downloads (Phase 7) require user input/approval and will not be faked.
