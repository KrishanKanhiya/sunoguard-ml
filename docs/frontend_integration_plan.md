# SunoGuard AI — Frontend-to-Backend Integration Plan (Step 0 Discovery)

## 1. Frontend Architecture & Current State Audit
- **Location:** `../frontend/` (`sunoguard-frontend@1.0.0`)
- **Framework & Build:** React `19.0.0`, TypeScript `5.7.3` (`strict: true`), Vite `6.1.0`, Tailwind CSS `3.4.17` + PostCSS.
- **State, Routing & Visualization:**
  - `react-router-dom` `7.1.5` (17 routes)
  - `@tanstack/react-query` `5.66.0` (`src/hooks/useSunoGuardData.ts`)
  - `zustand` `5.0.3` (`src/stores/useAppStore.ts`, persisted in `localStorage`)
  - Custom Tailwind industrial components (`src/components/ui/{Primitives.tsx,Modal.tsx,ToastViewport.tsx}`), `framer-motion`, `recharts`, `wavesurfer.js`, real Web Audio DSP (`src/services/audio/{dsp.ts,wavEncoder.ts}`).
- **Critical Integration & Security Gaps Discovered:**
  1. **API Key Exposed in Browser Bundle (MUST FIX):** `frontend/.env.example`, `src/stores/useAppStore.ts`, and `src/services/api/client.ts` currently read `VITE_API_KEY` (`dev-local-api-key`) and attach `X-API-Key` directly in browser `fetch` / `XMLHttpRequest`. That ships the API key inside compiled JS assets (`dist/assets/*.js`).
     - *Fix:* Remove all `VITE_API_KEY` / client-side API key defaults from frontend code and `.env.example`. Route all browser API calls through `/api` (`VITE_API_BASE_URL=/api` by default):
       - **Dev (`npm run dev`):** Vite `server.proxy` forwards `/api/*` -> `http://127.0.0.1:8000/*` and injects `X-API-Key` server-side from Node env (`SUNOGUARD_PROXY_API_KEY` / `API_KEY`, never `VITE_*`).
       - **Production / Docker (`docker compose up`):** Nginx container serves the built Vite SPA on `:3000` (and `/api/*`) and reverse-proxies `/api/*` -> `http://api:8000/*` with `proxy_set_header X-API-Key "${SUNOGUARD_API_KEY}";` injected server-side at container startup (`envsubst`). Zero secrets exist in `dist/`.
  2. **Manual Types Instead of OpenAPI Codegen:** `src/types/api.ts` was handwritten instead of generated from FastAPI `/openapi.json`.
     - *Fix:* Add `openapi-typescript` + `npm run gen:api` producing committed `src/services/api/generated.ts` and a CI contract-check script verifying zero drift from FastAPI `app.openapi()`.
  3. **API Client Completeness (`src/services/api/client.ts`):** Missing request timeouts, `X-Request-ID` generation, bounded GET retries on network/5xx failures, friendly HTTP-status-to-message normalization (`401`, `403`, `413`, `415`, `422` `error_type`, `429`, `500`, `0`), and `401` session handling.
  4. **Mock Data Gating (`src/services/api/demoAdapter.ts`):** `demoAdapter.ts` contains synthetic `[DEMO]` fixtures controlled by `useAppStore.demoMode`. It is currently reachable whenever toggled in Settings even without a dev env flag.
     - *Fix:* Gate mock fixtures strictly behind `import.meta.env.VITE_USE_MOCKS === 'true'` (default `'false'`). Disable Demo Mode in production builds cleanly.
  5. **Unsupported Types & Weak-Scope Guardrails:**
     - `MachineFormModal.tsx` currently allows submitting `pump` and `valve` when registering a machine, which succeeds in DB (`MachineCreateRequest`) and then 404s during `/v1/analyze` because `v1.0.0` only ships `fan` and `slider` (`id_00`, `id_02`, `id_04`, `id_06`).
     - *Fix:* Lock `machine_type` creation to `fan` / `slider` and `machine_model_id` dropdown to `id_00` / `id_02` / `id_04` / `id_06`, explicitly displaying `"pump & valve: Not supported yet in v1.0.0"` in the selector UI. Surface `fan/id_00` and `fan/id_04` (lower accuracy) + `slider/id_04` and `slider/id_06` (small validation sets `n_val=53`) caution badges on Machine Detail, Analysis, and Models screens.
  6. **Calibration Wizard Safety (`MachineDetailPage.tsx`):** Missing an explicit `"verified healthy audio only"` checkbox confirmation before uploading calibration clips, missing a clear `"uncalibrated machine alerts suppressed / unreliable"` banner, and missing side-by-side **before vs after threshold** diff after finalization.
  7. **Analysis Upload Validation & Browser Recording (`AnalysisPage.tsx`):** Needs strict `.wav` validation mode feedback, client-side size (`<= 15 MB`) and duration (`>= 0.5 s`, `<= 120 s`) checks, progress + cancel + friendly error mapping, plus real MediaRecorder -> 16 kHz mono 16-bit PCM WAV capture.
  8. **Missing Tests & Full-Stack Compose:** Zero unit tests, zero MSW tests, zero Playwright E2E tests, and no `frontend` service + `api` healthcheck in `backend/docker-compose.yml`.

---

## 2. Real OpenAPI Contract (`/openapi.json`) vs `docs/api_contract_notes.md`
Inspected directly from `sunoguard_api.main:create_app(APISettings()).openapi()`:

| Endpoint | Method | Auth | Request / Query / Body Schema | Response Schema |
| :--- | :--- | :--- | :--- | :--- |
| `/v1/health` | `GET` | Public | — | `HealthResponse` (`status: "ok"`, `app_version`) |
| `/v1/ready` | `GET` | Public | — | `ReadyResponse` (`status: "ready" \| "not_ready"`, `models_loaded`, `release_version`, `db_reachable`, `checksums_verified_count`) |
| `/metrics` | `GET` | Public | — | `text/plain; version=0.0.4` |
| `/v1/models` | `GET` | `X-API-Key` | — | `list[ModelInfoResponse]` |
| `/v1/machines` | `POST` | `X-API-Key` | `MachineCreateRequest` | `201 MachineResponse` |
| `/v1/machines` | `GET` | `X-API-Key` | `limit`, `offset` | `list[MachineResponse]` |
| `/v1/machines/{machine_id}` | `GET` | `X-API-Key` | path `machine_id: uuid` | `MachineResponse` |
| `/v1/machines/{machine_id}` | `PATCH` | `X-API-Key` | `MachineUpdateRequest` | `MachineResponse` |
| `/v1/machines/{machine_id}` | `DELETE` | `X-API-Key` | path `machine_id: uuid` | `204 No Content` |
| `/v1/machines/{machine_id}/history` | `GET` | `X-API-Key` | `limit`, `offset` | `HistoryResponse` (`total`, `items: list[HistoryItem]`) |
| `/v1/analyze` | `POST` | `X-API-Key` | Multipart `Body_analyze_wav_v1_analyze_post` (`machine_id`, `device_info_json?`, `file`) | `201 AnalyzeResponse` |
| `/v1/analyses` | `GET` | `X-API-Key` | `machine_id?`, `status?`, `limit`, `offset` | `list[AnalysisDetailResponse]` |
| `/v1/analyses/{analysis_id}` | `GET` | `X-API-Key` | path `analysis_id: uuid` | `AnalysisDetailResponse` |
| `/v1/alerts` | `GET` | `X-API-Key` | `acknowledged?`, `machine_id?`, `limit`, `offset` | `list[AlertResponse]` |
| `/v1/alerts/{alert_id}/ack` | `POST` | `X-API-Key` | `AlertAckRequest` (`acknowledged_by`) | `AlertResponse` |
| `/v1/machines/{machine_id}/calibration/start` | `POST` | `X-API-Key` | `CalibrationStartRequest` (`device_metadata`) | `201 CalibrationStartResponse` |
| `/v1/machines/{machine_id}/calibration/clips` | `POST` | `X-API-Key` | Multipart (`session_id`, `label="healthy"`, `file`) | `201 CalibrationClipResponse` |
| `/v1/machines/{machine_id}/calibration/finalize` | `POST` | `X-API-Key` | `CalibrationFinalizeRequest` (`session_id?`) | `CalibrationFinalizeResponse` |
| `/v1/machines/{machine_id}/calibration/rollback` | `POST` | `X-API-Key` | path `machine_id: uuid` | `CalibrationStatusResponse` |
| `/v1/machines/{machine_id}/calibration` | `GET` | `X-API-Key` | path `machine_id: uuid` | `CalibrationStatusResponse` |
| `/v1/machines/{machine_id}/drift` | `GET` | `X-API-Key` | path `machine_id: uuid` | `DriftStatusResponse` |

### Discrepancies Noted vs `docs/api_contract_notes.md`
1. `docs/api_contract_notes.md` §3 lists offline Python `predict()` keys (`waveform_path`, `spectrogram_path`, `heatmap_path`, `n_chunks`), whereas `/openapi.json` `AnalyzeResponse` omits plot URI fields (since `generate_plots=false` on the server; waveforms/spectrograms are rendered in-browser) and adds persistence/UX fields: `analysis_id`, `recording_id`, `calibration_state`, `confidence`, `alert_raised`, `alert_id`, `recording_name`, `created_at`.
2. `/v1/analyze` takes `machine_id` (registered UUID) + `device_info_json` + `file` (not standalone `machine_type` / `machine_model_id` form params — those come from the registered `MachineORM` record and are echoed back on `AnalyzeResponse`).
3. Missing `X-API-Key` returns **HTTP 401**, invalid key returns **HTTP 403**, unsupported extension/MIME returns **HTTP 415**, oversize returns **HTTP 413**, audio validation errors return **HTTP 422** with `{ detail, error_type }`, and rate limiting returns **HTTP 429**.

---

## 3. Screen-by-Screen Endpoint Map & Gaps

| Screen / Route | Endpoints Consumed | Status & Identified Gaps |
| :--- | :--- | :--- |
| **AppShell (`*`)** | `GET /v1/health`, `GET /v1/ready`, `GET /v1/alerts?acknowledged=false` | Add unread alert badge counter + proxy auth indicator; remove client `apiKey` input/storage. |
| **Login / Register (`/login`, `/register`)** | `GET /v1/ready` | Remove browser API-key entry (`X-API-Key` now injected by proxy); clearly state operator workspace session + handle 401 redirect. |
| **Dashboard (`/dashboard`)** | `GET /v1/machines`, `GET /v1/analyses`, `GET /v1/alerts?acknowledged=false`, `GET /v1/ready` | Already wired; remove fallback mock triggers and verify empty/error/retry states. |
| **Machines (`/machines`, `MachineFormModal`)** | `GET /v1/machines`, `POST /v1/machines`, `PATCH /v1/machines/{id}`, `DELETE /v1/machines/{id}` | Disable `pump` / `valve` creation in `MachineFormModal` with explicit `"Not supported yet in v1.0.0"` message; show scope caution tags. |
| **Machine Detail & Calibration (`/machines/:machineId`)** | `GET /v1/machines/{id}`, `GET /v1/machines/{id}/history`, `GET /v1/analyses?machine_id=...`, `GET /v1/alerts?machine_id=...`, `GET/POST .../calibration/*`, `GET .../drift`, `GET /v1/models` | Needs paginated `/history` (`offset`/`limit`), explicit uncalibrated warning banner, `"healthy only"` confirmation checkbox, before/after calibration thresholds comparison, scope caution badges (`fan/id_00`, `fan/id_04`, `slider/id_04`, `slider/id_06`), and `"Re-calibrate now"` CTA on drift alert. |
| **Analyze Audio (`/analysis`)** | `GET /v1/machines`, `GET /v1/models`, `POST /v1/analyze` | Strict `.wav` client validation (`size <= 15 MB`, `duration >= 0.5 s`), progress + cancel + friendly `ApiError` mapping, `MediaRecorder` -> 16 kHz PCM WAV, `CircularScoreGauge`, weak-scope & uncalibrated notices. |
| **History (`/history`) & Recordings (`/recordings`)** | `GET /v1/machines`, `GET /v1/machines/{id}/history` (when filtered to a machine) or `GET /v1/analyses` | Wire real server pagination (`total`, `limit`, `offset`) when machine filter selected, status filter, local timezone formatting, and trend chart. |
| **Reports (`/reports`, `/reports/:analysisId`)** | `GET /v1/analyses`, `GET /v1/analyses/{id}`, `GET /v1/machines/{id}` | Already wired cleanly; render score thresholds & `per_frame_errors`. |
| **Alerts (`/alerts`)** | `GET /v1/alerts`, `POST /v1/alerts/{id}/ack`, `GET /v1/machines`, `GET /v1/analyses` | Add optimistic acknowledgment with rollback on error + unread counter + polling. |
| **Models (`/models`) & Monitoring (`/monitoring`) & Insights (`/insights`) & Analytics (`/analytics`)** | `GET /v1/models`, `GET /v1/ready`, `GET /v1/machines`, `GET /v1/analyses`, `GET /v1/machines/{id}/drift` | Add explicit weak-accuracy (`fan/id_00`, `fan/id_04`) & small-val (`slider/id_04`, `slider/id_06`) badges and system `/health` + `/ready` + `/drift` prompt. |
| **Settings (`/settings`)** | `GET /v1/health`, `GET /v1/ready` | Remove browser API-key input/storage; replace Demo toggle with read-only indicator of `VITE_USE_MOCKS` (off by default). |
| **Endpoint without UI screen:** `GET /metrics` | Scraped by Prometheus/monitoring tooling (operational infra endpoint; optionally linked in Settings diagnostics). | No UI gap; documented in `docs/frontend_integration.md`. |

---

## 4. Phased Implementation Plan
1. **Env, CORS & Reverse Proxy:**
   - Update `frontend/.env.example` (`VITE_API_BASE_URL=/api`, `VITE_USE_MOCKS=false`, dev proxy target vars without `VITE_` prefix).
   - Update `frontend/vite.config.ts` with `/api` proxy stripping prefix and injecting `X-API-Key` from server-only env (`SUNOGUARD_API_KEY` / `API_KEY`).
   - Add `frontend/Dockerfile` + `frontend/nginx.conf.template` (injecting `X-API-Key` server-side on `/api/*`), tighten production CORS validation in `backend/sunoguard_api/config.py`, and add `frontend` service + `api` healthcheck to `backend/docker-compose.yml`.
2. **Generated OpenAPI Types & Hardened API Client:**
   - Add `openapi-typescript`, `npm run gen:api`, commit `src/services/api/generated.ts`, and add `sunoguard-ml/scripts/check_openapi_contract.py` + CI check.
   - Upgrade `src/services/api/client.ts` (timeouts, `X-Request-ID`, GET retries, normalized `ApiError`, friendly human-readable messages, 401 auth handler, zero API key in browser) and lock `demoAdapter` behind `VITE_USE_MOCKS === 'true'`.
3. **Wire & Polish Every Screen (Analyze -> Machines/Calibration -> History/Alerts -> Models/Settings):**
   - Enforce `fan`/`slider` + `id_00/02/04/06` dropdowns & `"not supported yet"` for `valve`/`pump`.
   - Enforce client `.wav` + size + `>= 0.5 s` check, upload progress, cancel, friendly error display, `MediaRecorder` WAV capture, calibration healthy-only guard & before/after diff, drift recalibrate CTA, optimistic alert ack with rollback, and weak-scope/small-val caution badges.
4. **Tests & CI:**
   - Vitest + Testing Library + MSW (`src/tests/`): unit tests for `client.ts` error mapping/retries/headers + MSW integration tests for Analyze (`201`, `422`, `404`, `401`, `429`, `500`, network failure) and Calibration flows.
   - Playwright E2E test (`frontend/e2e/sunoguard.spec.ts`): real workflow with held-out `fan/id_00` normal & abnormal clips (skips gracefully if MIMII dataset is absent).
   - OpenAPI contract drift check in `.github/workflows/ci.yml`.
5. **Docs & Verification:**
   - Create `sunoguard-ml/docs/frontend_integration.md`, update `sunoguard-ml/README.md`, `frontend/README.md`, `backend/README.md`, `sunoguard-ml/CHANGELOG.md`, and `sunoguard-ml/Makefile`.
   - Verify no API key appears anywhere inside `frontend/dist/`.
