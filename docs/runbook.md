# SunoGuard AI Operations & Incident Runbook

## 1. Readiness Failures (`GET /v1/ready -> 503`)
1. **`db_reachable: false`:**
   - Check PostgreSQL container/service health: `docker compose ps postgres` and `docker compose logs postgres`.
   - Verify `SUNOGUARD_DATABASE_URL` credentials and network reachability; re-run `alembic upgrade head`.
2. **Startup Failure (`CHECKSUMS.sha256` mismatch or missing bundle):**
   - Run `(cd "$SUNOGUARD_RELEASE_DIR" && sha256sum -c CHECKSUMS.sha256)`.
   - Re-download or re-mount clean immutable release bundle; never set `SUNOGUARD_VERIFY_RELEASE_CHECKSUMS=false` in production.

---

## 2. False-Positive Alert Storm
1. **Check Calibration State:** Inspect `GET /v1/machines/{id}/calibration`. Ensure `allow_uncalibrated_alerts` remains `false` so uncalibrated machines never page operators.
2. **Immediate Mitigation (Rollback Overlay):**
   - Run `POST /v1/machines/{id}/calibration/rollback` to restore the prior `machine_calibrations` overlay or return safely to `uncalibrated`.
3. **Check Environmental / Sensor Drift:**
   - Query `GET /v1/machines/{id}/drift`. If `drift_detected=true` (`|z| >= 2.0`), verify physical smartphone mounting/distance (`0.3–1.0 m`, OS DSP off) and capture a fresh **3–5 minute** healthy calibration session (`/calibration/start -> clips -> finalize`).
4. **Acknowledge Stale Alerts:** Acknowledge triaged alerts via `POST /v1/alerts/{alert_id}/ack`.

---

## 3. Weak-Scope Handling (`fan/id_00`, `slider/id_04`, `slider/id_06`)
- `GET /v1/models` surfaces `weak_scope_flags`:
  - `fan/id_00`: `weak_clean_auc` (lower clean recall at `ms15`); `/v1/analyze` reports `confidence="standard_weak_scope"`. Combine alerts with physical inspection or multi-clip trend review.
  - `slider/id_04` / `slider/id_06`: `small_val_normal(n=53)`; rely on on-site 3–5 minute calibration (`18+` clips) to stabilize site thresholds.

---

## 4. Rolling Back a Model Release Version
1. Update `SUNOGUARD_RELEASE_DIR` back to `/app/artifacts/release/v1.0.0` (verified 33/33 `CHECKSUMS.sha256`).
2. Restart the API service (`docker compose up -d api`). `ModelRegistry` reloads the target release at startup and keeps existing per-machine PostgreSQL calibration overlays intact (or trigger machine recalibration if feature normalization changed across major releases).

---

## 5. Observability & Prometheus Monitoring
Scrape `GET /metrics` (`text/plain; version=0.0.4`) for:
- `sunoguard_models_loaded`
- `sunoguard_http_requests_total`
- `sunoguard_analyze_status_total`
- `sunoguard_alerts_raised_total`
- `sunoguard_type_fallback_total`
- `sunoguard_inference_latency_ms_sum` / `_count`
