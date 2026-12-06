# SunoGuard AI — Full-Stack Frontend Integration Guide

## 1. System Architecture
```text
+----------------------------------+         HTTP (/api/*)          +--------------------------------------+
|  Browser (React + Vite SPA)      | -----------------------------> |  Server Proxy                        |
|  - Zero API keys in JS bundle    |   X-Request-ID (per call)      |  - Dev: Vite server.proxy            |
|  - WaveSurfer + 1024-pt STFT     |   No X-API-Key header          |  - Prod/Docker: Nginx reverse proxy  |
|  - Client WAV / 0.5s / 15MB guard|                                |  - Injects X-API-Key server-side     |
+----------------------------------+                                +------------------+-------------------+
                                                                                       |
                                                                                       | HTTP (X-API-Key + X-Request-ID)
                                                                                       v
+----------------------------------+                                +--------------------------------------+
|  PostgreSQL 16 (`pgdata`)        | <---- async SQLAlchemy 2.0 --- |  FastAPI (`sunoguard_api`)           |
|  - machines, model_versions      |       + Alembic (0001/0002)    |  - Preloaded v1.0.0 ONNX (8 scopes)  |
|  - recordings, analyses, alerts  |                                |  - Debounced alerts & calibration    |
|  - machine_calibrations, clips   |                                |  - SHA-256 CHECKSUMS verification    |
+----------------------------------+                                +--------------------------------------+
```

### API Key & Authentication Security Model
- **Browser code never receives or sends `X-API-Key`:** All UI API calls target `VITE_API_BASE_URL=/api`.
- **Development (`npm run dev`):** `frontend/vite.config.ts` loads non-`VITE_` server variables (`SUNOGUARD_DEV_API_TARGET`, `SUNOGUARD_PROXY_API_KEY`) strictly inside Vite's Node process, rewrites `/api/*` -> `/*`, and attaches `X-API-Key` on outbound proxy requests.
- **Production / Docker (`docker compose up`):** `frontend/Dockerfile` + `frontend/nginx.conf.template` inject `proxy_set_header X-API-Key "${SUNOGUARD_API_KEY}";` at container startup via `envsubst` inside Nginx (`ports: 3000:80`).

---

## 2. Environment Variables

### `frontend/.env.example`
| Variable | Scope | Default | Purpose |
| :--- | :--- | :--- | :--- |
| `VITE_API_BASE_URL` | Browser bundle | `/api` | Same-origin proxy prefix used by `src/services/api/client.ts`. |
| `VITE_USE_MOCKS` | Browser bundle | `false` | Must remain `false` in production; only `'true'` unlocks dev demo mode fixtures. |
| `SUNOGUARD_DEV_API_TARGET` | Vite Node proxy only | `http://127.0.0.1:8000` | Local FastAPI upstream target during `npm run dev`. |
| `SUNOGUARD_PROXY_API_KEY` | Vite Node proxy only | `dev-local-api-key` | Matches `SUNOGUARD_API_KEYS` on local FastAPI backend; never bundled into `dist/`. |

### `backend/.env.example` (Relevant Frontend Networking Settings)
- `SUNOGUARD_API_KEYS`: Comma-separated valid API keys (`dev-local-api-key` locally; strong secret in production).
- `SUNOGUARD_CORS_ORIGINS`: Allowed origins (`http://localhost:3000,http://127.0.0.1:3000,http://localhost:5173,http://127.0.0.1:5173`). Wildcard `*` is rejected by `APISettings` when `SUNOGUARD_ENVIRONMENT=production`.

---

## 3. Running Locally vs Docker Compose

### Option A — Docker Compose Full Stack (Postgres + FastAPI + Nginx Frontend Proxy)
```bash
cd backend
cp .env.example .env
# Edit backend/.env to set strong POSTGRES_PASSWORD and SUNOGUARD_API_KEYS in non-dev environments
docker compose up --build
```
- **Frontend SPA + `/api` proxy:** `http://localhost:3000` (waits for `api` `service_healthy` `/v1/ready` healthcheck, which waits for `postgres` `service_healthy`).
- **Direct FastAPI & OpenAPI Swagger:** `http://localhost:8000/docs`

### Option B — Local Hybrid Development (`uvicorn` + `npm run dev`)
```bash
# Terminal 1 — FastAPI (from sunoguard-ml/ venv or WSL2)
cd backend
alembic -c alembic.ini upgrade head
uvicorn sunoguard_api.main:get_app --factory --host 127.0.0.1 --port 8000 --reload

# Terminal 2 — Vite Dev Server + /api Proxy (from frontend/)
cd frontend
cp .env.example .env
npm install
npm run dev
```
Open `http://127.0.0.1:5173` (or `http://localhost:5173`).

### OpenAPI Type Generation & Contract Verification
```bash
# Regenerate backend/openapi.json and frontend/src/services/api/generated.ts
cd sunoguard-ml
make gen-api

# Verify zero drift (runs automatically in GitHub Actions CI)
make contract-check
```

---

## 4. Testing Summary
- **Frontend Unit & MSW Integration (`cd frontend && npm test`):** Tests error normalization (`0`, `401`, `403`, `404`, `413`, `415`, `422`, `429`, `500`), zero browser `X-API-Key` headers, GET-only retries, Analyze UI flow, and Calibration Wizard healthy-only gate + before/after thresholds diff.
- **Real Full-Stack E2E (`cd frontend && npm run e2e`):** Uses held-out MIMII `fan/id_00` clips (`data/raw/6_dB_fan/fan/id_00/normal/00000606.wav` -> `Healthy`, `data/raw/6_dB_fan/fan/id_00/abnormal/00000000.wav` -> `Critical`), verifies History entries, and acknowledges the raised Alert (skips gracefully if MIMII clips or running stack are absent).

---

## 5. Troubleshooting
- **CORS errors (`Access-Control-Allow-Origin`):** Ensure the browser origin (`http://localhost:5173` or `http://localhost:3000`) is listed in `SUNOGUARD_CORS_ORIGINS`, or route through `/api` (same-origin Vite/Nginx proxy). Note `*` is disallowed in `production`.
- **HTTP `401` / `403` Unauthorized:** Check that `SUNOGUARD_PROXY_API_KEY` (dev) or `SUNOGUARD_API_KEY` (Nginx container) matches `SUNOGUARD_API_KEYS` on the backend.
- **HTTP `413` Request Entity Too Large:** Backend enforces `SUNOGUARD_MAX_UPLOAD_BYTES=15728640` (15 MB) and Nginx configures `client_max_body_size 20m`. Split recordings longer than 120s / 15 MB.
- **HTTP `422` Validation Errors:**
  - `TooShortAudioError`: Clip is `< 0.5 s`. Record/upload longer audio.
  - `SilentAudioError`: RMS amplitude `< 1e-4` (muted or disconnected mic).
  - `CorruptAudioError`: Unreadable/truncated WAV header.
- **HTTP `404` on Analysis:** `v1.0.0` requires an exact `(machine_type, machine_model_id)` in `{fan, slider} × {id_00, id_02, id_04, id_06}`. `valve` and `pump` are not supported yet.
- **Phone / Room Noise Drift:** Smartphone mics shift spectral baselines upward until calibrated. Open **Machine Detail → Machine Settings & Calibration**, collect 3–5 minutes (`>= 180 s`) of verified healthy audio, and finalize `mean_std(1.5, 3.0)` thresholds before enabling production alerts.
