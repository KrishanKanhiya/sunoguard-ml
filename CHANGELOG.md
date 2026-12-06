# Changelog

All notable changes to `sunoguard-ml` are documented in this file.

## [Unreleased]

### Phase 5 — FastAPI + PostgreSQL Backend & Calibration Overlay API
- **Preloaded Inference Contract (`src/sunoguard/inference/predictor.py`):** Added `PreloadedBundle`, `load_bundle()`, and `predict_with_bundle(..., thresholds_override=...)` so FastAPI preloads ONNX/TorchScript bundles once at startup while preserving `predict()` parity.
- **FastAPI Backend (`../backend/sunoguard_api/`):** Added `APISettings`, `ModelRegistry` (with SHA-256 `CHECKSUMS.sha256` verification), async SQLAlchemy 2.0 ORM (`models_orm.py`), Alembic migrations (`0001_initial_schema`, `0002_calibration_and_alert_state`), API-key auth + sliding-window rate limiter + safe streaming WAV upload (`security.py`), debounced alerting (`services/alerts.py`), 3–5 min healthy calibration workflow + rollback + rolling drift check (`services/calibration.py`), and Prometheus `/metrics`.
- **Packaging & Verification:** Added `../backend/{Dockerfile.api,docker-compose.yml,.env.example,alembic.ini,pyproject.toml}`, `Makefile` targets (`api-dev`, `api-test`, `compose-up`), `tests/test_api.py` (PostgreSQL offline DDL + SQLite migrations, auth, real held-out & synthetic inference parity, calibration, alert debounce, rollback, drift, 4xx mapping), and `scripts/load_test_api.py` (`58.63 ms` warm inference p50, `219.62 ms` E2E p50, `16.60 rps` on real held-out `fan/id_00` WAV saved to `reports/api_load_test.json`).

### Phase 6 — Real-Phone Validation Tooling & Weak-Scope Study
- **Protocol & CLI Tooling:** Added [docs/real_phone_protocol.md](docs/real_phone_protocol.md), [docs/calibration_ux.md](docs/calibration_ux.md), [data/real_phone/metadata_template.csv](data/real_phone/metadata_template.csv), `src/sunoguard/data/phone_ingest.py` (`sunoguard ingest-phone`), `src/sunoguard/evaluation/real_phone.py` (`sunoguard evaluate-real`), and synthetic fixture tests in `tests/test_phase6_phone_tools.py`.
- **Weak-Scope Study (`docs/results/phase6_weak_scope_study.md`):** Showed `conv_ae + clip_dc` underperforms `v1.0.0` `dense_ae` on `fan/id_00` (`0.6896` vs `0.8203`) and `fan/id_04` (`0.8929` vs `0.9253`), and identified why stationary `fan` scopes drop `-38.9%` to `-43.0%` `val_cv` under `mean` vs `top_k(10%)` aggregation (`fan/id_00` AUC `0.8203 -> 0.8759`, `fan/id_04` `0.9253 -> 0.9784`), whereas impulsive `slider` scopes require `top_k(10%)` (`v1.0.0` left immutable pending `v1.1.0` multi-seed approval).

### Phase 7 — CI/CD, Type Fallback, Drift Monitoring & Release Tooling
- **CI/CD & Pre-Commit:** Added `.github/workflows/ci.yml` (`3.11`/`3.12` matrix, lint/mypy/alembic/pytest/`pip-audit`/Docker + frontend & OpenAPI contract job), `.github/workflows/release.yml`, and `.pre-commit-config.yaml`.
- **Configs & Packager:** Added `configs/fan_slider_6db_p3_per_type.yaml`, `configs/phase7_valve_pump_cross_snr.yaml`, `scripts/build_release.py` (with immutable `v1.0.0` guard and `CHECKSUMS.sha256` generator), `scripts/estimate_zenodo_sizes.py` (`reports/zenodo_download_sizes.json`: `14.57 GB` for `6 dB` `valve`+`pump`, `82.96 GB` remaining across all 10 archives vs `93.57 GB` free disk), [docs/deployment.md](docs/deployment.md), [docs/runbook.md](docs/runbook.md), and `tests/test_phase7_fallback_and_release.py`.

### Frontend Integration & Full-Stack Hardening (`../frontend/` & `../backend/`)
- **Reverse-Proxy API Auth (Zero Browser Secrets):** Removed all `VITE_API_KEY` / client-side `X-API-Key` references; routed UI traffic through `/api` with Vite `server.proxy` (dev) and Nginx `nginx.conf.template` + `frontend/Dockerfile` (Docker Compose) injecting `X-API-Key` server-side. Added production wildcard CORS rejection in `../backend/sunoguard_api/config.py`, `api` healthcheck and `frontend` service in `../backend/docker-compose.yml`.
- **OpenAPI Codegen & Hardened Client:** Added `scripts/export_openapi.py` (`../backend/openapi.json`), `npm run gen:api` (`../frontend/src/services/api/generated.ts`), `scripts/check_openapi_contract.py` + CI contract gate, request timeouts, `X-Request-ID`, GET-only transient retries, `401` session banner, friendly HTTP error normalization, and `VITE_USE_MOCKS=false` mock gating.
- **Screen Wiring & Safety UX:** Restricted machine registration UI to supported `v1.0.0` types (`fan`/`slider` + `id_00/02/04/06`, disabling `valve`/`pump`), surfaced weak-scope/small-val caveats and drift recalibration prompts, enforced explicit healthy-only confirmation and before/after threshold comparison in Calibration Wizard, and added optimistic alert acknowledgment with rollback.
- **Tests & Docs:** Added Vitest unit + MSW integration tests (`12 passed`), real-clip Playwright E2E test (`frontend/e2e/sunoguard.spec.ts`, verified on held-out `fan/id_00` clips `00000606.wav` and `00000000.wav`), `docs/frontend_integration_plan.md`, `docs/frontend_integration.md`, and `Makefile` frontend/contract targets.

## [1.0.0] - 2026-11-30

### Selected Release Artifacts (`artifacts/release/v1.0.0/`)
- Packaged 8 production `dense_ae` (`per_machine_id`, `seed=42`) bundles (`fan/id_00`, `fan/id_02`, `fan/id_04`, `fan/id_06`, `slider/id_00`, `slider/id_02`, `slider/id_04`, `slider/id_06`) trained on MIMII `6 dB` SNR (`9,644` validated WAVs, manifest SHA-256 `9836d79e5fa9c4dc213c858cd4bdde1680a0aee3d3ce850bb551ebae7720aa44`) with TorchScript (`model.ts.pt`), ONNX (`model.onnx`), train-only scaler (`scaler.json`), updated `model_card.json`, `release_manifest.json`, and `CHECKSUMS.sha256` (`18 MB` total, `33/33` SHA-256 verified).
- Applied Phase 3 robustness & calibration recipe (`configs/fan_slider_6db_p3.yaml`, `config_hash=5a2bfe259c6e4a10`, `feature_hash=7b334bc776df`): `clip_norm_mode="clip_dc"`, `random_gain_prob=0.0`, and `mean_std` (`n_std_warning=1.5`, `n_std_critical=3.0`) calibration.
- Updated regenerated `model_card.json` files with the corrected piecewise monotonic `score_to_health_mapping.formula` string, split counts from `data/splits/splits_summary.json`, phone-stress metrics, limitations, and MIMII `CC BY-SA 4.0` attribution.

### Bug Fixes & Inference Safety
- **Unified Status Classification (`src/sunoguard/training/scoring.py`, `metrics.py`, `evaluator.py`):** Introduced `classify_status()` (`Healthy < warning_threshold <= Warning < critical_threshold <= Critical`) across both evaluation and `predict()` (`score_to_health()`), eliminating `health < 70` vs `score >= threshold` divergence.
- **Type-Only Fallback Routing (`src/sunoguard/inference/predictor.py`):** Fixed `resolve_exported_bundle()` so missing or unknown `machine_id` falls back strictly to an explicit `per_machine_type` bundle (`granularity == "per_machine_type"` or `scope == machine_type`) and otherwise raises `FileNotFoundError`, never routing silently to an arbitrary unit (`fan/id_00`).
- **Fail-Loud `CNNEmbedding` Guard (`src/sunoguard/inference/predictor.py`):** Replaced silent `-max_softmax` fallback when `use_onnx=True` or `embeddings.ts.pt` / density statistics are missing on `mahalanobis`/`gmm` bundles with explicit `ValueError` / `FileNotFoundError`.

### Documentation & Quality Assurance
- Added [docs/results/phase3_summary.md](docs/results/phase3_summary.md), [docs/model_selection.md](docs/model_selection.md), [docs/api_contract_notes.md](docs/api_contract_notes.md), and `reports/phase4_candidates.csv`.
- Verified `make lint`, `make typecheck` (`48` files), `make test` (`25 passed`), and full standalone `v1.0.0` verification (`320` test clips, `max |PT - ONNX| <= 2.03e-06`, `40/40` status parity per scope, edge-case rejection, determinism, and fresh idle CPU latency benchmark).
